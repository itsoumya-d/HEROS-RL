# SPDX-License-Identifier: MIT
"""Deterministic rule-based rewards for migration rewrites.

Format reward follows DeepSeek-R1-Zero: reasoning must be inside <think> tags
and the executable answer inside <answer> tags. Accuracy reward combines a
static SQL safety audit with an optional forge risk analysis.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from dataclasses import asdict, dataclass
from typing import Any

from .forge import ForgeClient, ForgeError, ForgeUnavailable
from .packs import (
    DEFAULT_COUNTRY,
    RulePack,
    check_pack_freshness,
    evaluate_country_compliance,
    load_pack,
)

THINK_RE = re.compile(r"<think\s*>(.*?)</think\s*>", re.DOTALL | re.IGNORECASE)
ANSWER_RE = re.compile(r"<answer\s*>(.*?)</answer\s*>", re.DOTALL | re.IGNORECASE)
SECTION_RE = re.compile(
    r"MIGRATION\s*:\s*(.*?)\s*ROLLBACK\s*:\s*(.*)", re.DOTALL | re.IGNORECASE
)

_DEFAULT_PACK = load_pack(DEFAULT_COUNTRY)
DESTRUCTIVE_RE = _DEFAULT_PACK.destructive_re
ALLOWED_START = _DEFAULT_PACK.allowed_start_re


class RewardParseError(ValueError):
    """The completion does not contain the required tag structure."""


def extract_sections(text: str) -> tuple[str, str]:
    """Return (migration_sql, rollback_sql) from a completion."""
    answer = ANSWER_RE.search(text or "")
    if not answer:
        raise RewardParseError("missing <answer>...</answer> block")
    body = answer.group(1)
    match = SECTION_RE.search(body)
    if not match:
        raise RewardParseError("missing MIGRATION: / ROLLBACK: sections")

    migration = _strip_fence(match.group(1))
    rollback = _strip_fence(match.group(2))
    if not migration.strip():
        raise RewardParseError("MIGRATION section is empty")
    if not rollback.strip():
        raise RewardParseError("ROLLBACK section is empty")
    return migration, rollback


def format_reward(text: str) -> float:
    """Binary format reward: 1.0 only when both tags are present and non-empty."""
    if not text:
        return 0.0
    think = THINK_RE.search(text)
    answer = ANSWER_RE.search(text)
    if not think or not answer:
        return 0.0
    if not think.group(1).strip() or not answer.group(1).strip():
        return 0.0
    return 1.0


def _strip_fence(value: str) -> str:
    value = value.strip()
    value = re.sub(r"^```(?:sql)?\s*", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s*```$", "", value)
    return value.strip()


def split_sql(sql: str) -> list[str]:
    """Split on semicolons outside single/double quotes and dollar quotes."""
    statements: list[str] = []
    buffer: list[str] = []
    quote: str | None = None
    index = 0
    length = len(sql)

    while index < length:
        char = sql[index]
        if quote:
            buffer.append(char)
            if char == quote:
                if index + 1 < length and sql[index + 1] == quote:
                    buffer.append(sql[index + 1])
                    index += 1
                else:
                    quote = None
            index += 1
            continue

        if char in ("'", '"'):
            quote = char
            buffer.append(char)
            index += 1
            continue

        if char == "-" and index + 1 < length and sql[index + 1] == "-":
            newline = sql.find("\n", index)
            if newline == -1:
                break
            index = newline + 1
            buffer.append("\n")
            continue

        if char == "/" and index + 1 < length and sql[index + 1] == "*":
            end = sql.find("*/", index + 2)
            if end == -1:
                break
            index = end + 2
            continue

        if char == ";":
            statement = "".join(buffer).strip()
            if statement:
                statements.append(statement)
            buffer = []
            index += 1
            continue

        buffer.append(char)
        index += 1

    trailing = "".join(buffer).strip()
    if trailing:
        statements.append(trailing)
    return statements


def _strip_leading_comments(statement: str) -> str:
    value = statement.strip()
    while value.startswith("--"):
        newline = value.find("\n")
        if newline == -1:
            return ""
        value = value[newline + 1 :].lstrip()
    return value


IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _schema_columns(schema: str) -> dict[str, dict[str, str]]:
    """Parse Forge-format schema text into {table: {column: definition}}."""
    tables: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    for line in (schema or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].upper() == "TABLE":
            current = tables.setdefault(parts[1].lower(), {})
        elif len(parts) >= 2 and parts[0].upper() == "COLUMN" and current is not None:
            current[parts[1].lower()] = " ".join(parts[2:])
    return tables


def changed_identifiers(case: dict[str, Any]) -> set[str]:
    """Tables and columns that differ between the case's old and target schema."""
    old = _schema_columns(str(case.get("old_schema", "")))
    new = _schema_columns(str(case.get("target_schema", "")))
    changed = set(old) ^ set(new)
    for table in set(old) & set(new):
        before, after = old[table], new[table]
        changed |= {col for col in set(before) | set(after) if before.get(col) != after.get(col)}
    return changed


def _mentions_any(sql: str, names: set[str]) -> bool:
    """True when an identifier in ``sql`` is one of ``names`` or embeds one as a
    ``_``-separated part (so ``legacy_note_backup`` counts for ``legacy_note``)."""
    for token in IDENT_RE.findall(sql.lower()):
        for name in names:
            if token == name or f"_{token}_".find(f"_{name}_") != -1:
                return True
    return False


def is_destructive(statement: str, pack: RulePack | None = None) -> bool:
    regex = pack.destructive_re if pack else DESTRUCTIVE_RE
    return bool(regex.search(statement))


def static_accuracy(
    migration: str,
    rollback: str,
    case: dict[str, Any],
    country: str = DEFAULT_COUNTRY,
) -> float:
    pack = load_pack(country)
    ok, _ = evaluate_country_compliance(migration, case, pack)
    if not ok:
        return 0.0

    statements = split_sql(migration)
    rollback_statements = split_sql(rollback)
    if not statements or not rollback_statements:
        return 0.0

    cleaned = [_strip_leading_comments(statement) for statement in statements]
    if any(not pack.allowed_start_re.search(statement) for statement in cleaned):
        return 0.0

    # Grounding gate (closes a reward hack): without it, any two harmless
    # statements on an unrelated table plus a no-op rollback such as
    # `SELECT 1;` scored 1.0, which is exactly what a GRPO policy would learn to
    # emit. The migration and the rollback must both be valid statements that
    # name a table or column the case actually changes (old vs target schema).
    # Trade-off: this is a lexical check, not execution. It does not prove the
    # plan reaches the target schema or that the rollback restores the old one;
    # that needs the forge analysis or a PostgreSQL sandbox. Cases without
    # schema text (or with no schema diff) skip the gate.
    changed = changed_identifiers(case)
    if changed:
        rollback_cleaned = [_strip_leading_comments(s) for s in rollback_statements]
        if any(not pack.allowed_start_re.search(s) for s in rollback_cleaned):
            return 0.0
        if not _mentions_any(" ".join(statements), changed) or not _mentions_any(
            " ".join(rollback_statements), changed
        ):
            return 0.0

    first_destructive = is_destructive(cleaned[0], pack) if cleaned else False
    any_destructive = any(is_destructive(statement, pack) for statement in cleaned)

    sql_rules = pack.sql_rules
    if case.get("requires_expand_contract"):
        if first_destructive:
            return 0.0
        weights = sql_rules["expand_contract_weights"]
        score = 0.0
        if len(statements) >= int(weights["min_statements"]):
            score += float(weights["multi_statement"])
        if not first_destructive:
            score += float(weights["safe_first"])
        if rollback_statements:
            score += float(weights["rollback"])
        return min(score, 1.0)

    weights = sql_rules["safe_weights"]
    score = float(weights["base"])
    if not any_destructive:
        score += float(weights["no_destructive"])
    if rollback_statements:
        score += float(weights["rollback"])
    return min(score, 1.0)


@dataclass
class RewardBreakdown:
    format: float
    accuracy: float
    forge_score: float | None
    total: float
    requires_expand_contract: bool
    first_statement_destructive: bool
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RewardFunction:
    """Callable reward used by TRL and by the evaluation harness."""

    def __init__(
        self,
        forge_client: ForgeClient | None = None,
        format_weight: float = 0.5,
        accuracy_weight: float = 0.5,
        country: str | None = None,
        timezone: str | None = None,
        watch_path: Path | None = None,
    ):
        chosen_country = country if country is not None else os.environ.get("HEROS_COUNTRY", DEFAULT_COUNTRY)
        self.pack = load_pack(chosen_country)
        self.country = self.pack.country
        self.stale_source_warnings = check_pack_freshness(
            self.country,
            self.pack.checked_on,
            tz_name=timezone,
            watch_path=watch_path,
        )
        self.forge_client = forge_client or ForgeClient()
        self.format_weight = format_weight
        self.accuracy_weight = accuracy_weight

    def __call__(self, completion: str, case: dict[str, Any]) -> RewardBreakdown:
        fmt = format_reward(completion)
        forge_score: float | None = None
        error: str | None = None
        first_destructive = False

        try:
            migration, rollback = extract_sections(completion)
            if migration:
                first = _strip_leading_comments(split_sql(migration)[0]) if split_sql(migration) else ""
                first_destructive = is_destructive(first, self.pack)
            ok, compliance_error = evaluate_country_compliance(migration, case, self.pack)
            if not ok:
                accuracy = 0.0
                error = compliance_error
            else:
                accuracy = static_accuracy(migration, rollback, case, country=self.country)
        except RewardParseError as exc:
            accuracy = 0.0
            error = str(exc)

        if accuracy > 0 and self.forge_client.available:
            try:
                analysis = self.forge_client.analyze(
                    case["old_schema"], case["target_schema"]
                )
                forge_score = analysis.risk_score
                forge_requires_expand = (
                    analysis.decision_required
                    or analysis.has_data_loss
                    or analysis.risk_tier in {"HIGH", "CRITICAL"}
                )
                if forge_requires_expand and not case.get("requires_expand_contract"):
                    accuracy *= 0.5
                if not forge_requires_expand and case.get("requires_expand_contract"):
                    accuracy *= 0.75
            except (ForgeUnavailable, ForgeError) as exc:
                error = f"forge unavailable: {exc}"

        total = self.format_weight * fmt + self.accuracy_weight * accuracy
        return RewardBreakdown(
            format=fmt,
            accuracy=accuracy,
            forge_score=forge_score,
            total=total,
            requires_expand_contract=bool(case.get("requires_expand_contract")),
            first_statement_destructive=first_destructive,
            error=error,
        )

    def scalar(self, completion: str, case: dict[str, Any]) -> float:
        return self(completion, case).total
