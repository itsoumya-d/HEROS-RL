# SPDX-License-Identifier: MIT
"""Rubric-driven verification, mechanical repair loop, and JSONL ledger for HEROS-RL."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

from .packs import DEFAULT_COUNTRY
from .rewards import RewardFunction, RewardParseError, extract_sections, format_reward

DEFAULT_RUBRIC_PATH = Path(__file__).resolve().with_name("rubric.json")
_FENCE_START_RE = re.compile(r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\n?")
_FENCE_END_RE = re.compile(r"\n?```\s*$")


@dataclass(frozen=True)
class VerifyCheckResult:
    name: str
    passed: bool
    weight: int
    mechanical: bool
    reason: str


@dataclass(frozen=True)
class VerifyResult:
    score: int
    threshold: int
    passed: bool
    checks: list[VerifyCheckResult]
    mechanical_failures: list[str]
    human_review_required: list[str]


@dataclass(frozen=True)
class RepairRound:
    round: int
    score_before: int
    score_after: int
    repairs_applied: list[str]
    human_review_required: list[str]
    passed: bool


@dataclass(frozen=True)
class RepairResult:
    passed: bool
    initial_score: int
    final_score: int
    rounds_executed: int
    repaired_payload: dict[str, Any]
    rounds: list[RepairRound]
    human_review_required: list[str]


def load_rubric(rubric_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate a data-driven verification rubric JSON file."""
    path = Path(rubric_path) if rubric_path is not None else DEFAULT_RUBRIC_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Rubric file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    checks = data.get("checks")
    if not isinstance(data, dict) or not isinstance(checks, list) or not checks:
        raise ValueError("Rubric JSON must include a non-empty 'checks' list")
    total_weight = sum(int(c["weight"]) for c in checks)
    if total_weight != 100:
        raise ValueError(f"Rubric weights must sum to 100, got {total_weight}")
    return data


def _validate_payload(payload: dict[str, Any]) -> None:
    if not isinstance(payload, dict) or not payload:
        raise ValueError("payload must be a non-empty dictionary")
    if not isinstance(payload.get("completion"), str):
        raise ValueError("payload['completion'] must be a string")
    if not isinstance(payload.get("case"), dict):
        raise ValueError("payload['case'] must be a dictionary")


def _strip_outer_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = _FENCE_START_RE.sub("", cleaned)
        cleaned = _FENCE_END_RE.sub("", cleaned)
    return cleaned.strip()


def verify_migration_output(
    payload: dict[str, Any],
    rubric_path: Path | str | None = None,
) -> VerifyResult:
    """Score a HEROS-RL migration completion payload from 0 to 100 using rubric.json."""
    _validate_payload(payload)
    rubric = load_rubric(rubric_path)
    weights = {c["name"]: (int(c["weight"]), bool(c.get("mechanical", False))) for c in rubric["checks"]}
    completion = payload["completion"]
    case = payload["case"]

    results: list[VerifyCheckResult] = []
    # 1. Envelope cleanliness (mechanical)
    w, mech = weights["envelope_cleanliness"]
    env_ok = bool(completion) and completion == _strip_outer_fences(completion)
    results.append(VerifyCheckResult("envelope_cleanliness", env_ok, w, mech, "ok" if env_ok else "outer whitespace or markdown fence detected"))

    # 2. Case metadata normalization (mechanical)
    w, mech = weights["case_metadata_normalized"]
    cid = payload.get("case_id")
    country = payload.get("country")
    meta_ok = isinstance(cid, str) and bool(cid.strip()) and cid == cid.strip() and isinstance(country, str) and bool(country.strip()) and country == country.strip()
    results.append(VerifyCheckResult("case_metadata_normalized", meta_ok, w, mech, "ok" if meta_ok else "case_id or country missing/untrimmed"))

    # 3. Reward weights in [0.0, 1.0] (mechanical)
    w, mech = weights["reward_weight_bounds"]
    fw, aw = payload.get("format_weight", 0.5), payload.get("accuracy_weight", 0.5)
    wt_ok = isinstance(fw, (int, float)) and isinstance(aw, (int, float)) and 0.0 <= float(fw) <= 1.0 and 0.0 <= float(aw) <= 1.0
    results.append(VerifyCheckResult("reward_weight_bounds", wt_ok, w, mech, "ok" if wt_ok else "format_weight/accuracy_weight out of [0.0, 1.0]"))

    # 4. Non-mechanical <think> + <answer> + MIGRATION:/ROLLBACK: sections
    w, mech = weights["think_and_answer_sections"]
    clean_text = _strip_outer_fences(completion)
    try:
        extract_sections(clean_text)
        sec_ok = format_reward(clean_text) == 1.0
        sec_reason = "ok" if sec_ok else "empty or missing <think>/<answer> block"
    except RewardParseError as exc:
        sec_ok = False
        sec_reason = str(exc)
    results.append(VerifyCheckResult("think_and_answer_sections", sec_ok, w, mech, sec_reason))

    # 5. Non-mechanical RewardFunction SQL safety & compliance check
    w, mech = weights["safe_migration_audit"]
    chosen_country = country.strip() if isinstance(country, str) and country.strip() else DEFAULT_COUNTRY
    reward_fn = RewardFunction(country=chosen_country)
    breakdown = reward_fn(clean_text, case)
    sql_ok = (not breakdown.first_statement_destructive) and breakdown.accuracy > 0.0 and breakdown.error is None
    sql_reason = "ok" if sql_ok else (breakdown.error or "destructive first SQL statement or zero accuracy")
    results.append(VerifyCheckResult("safe_migration_audit", sql_ok, w, mech, sql_reason))

    score = sum(r.weight for r in results if r.passed)
    threshold = int(rubric["threshold"])
    mech_fails = [r.name for r in results if not r.passed and r.mechanical]
    human_fails = [r.name for r in results if not r.passed and not r.mechanical]
    return VerifyResult(
        score=score,
        threshold=threshold,
        passed=(score >= threshold) and not human_fails,
        checks=results,
        mechanical_failures=mech_fails,
        human_review_required=human_fails,
    )


def _apply_mechanical_repairs(payload: dict[str, Any]) -> list[str]:
    repairs: list[str] = []
    cleaned = _strip_outer_fences(payload["completion"])
    if cleaned != payload["completion"]:
        payload["completion"] = cleaned
        repairs.append("stripped_outer_markdown_or_whitespace")

    cid = payload.get("case_id")
    if isinstance(cid, str) and cid != cid.strip():
        payload["case_id"] = cid.strip()
        repairs.append("trimmed_case_id")
    elif not isinstance(cid, str) or not cid.strip():
        fallback_id = str(payload["case"].get("id") or "unnamed-case").strip()
        payload["case_id"] = fallback_id
        repairs.append("filled_case_id_from_case")

    country = payload.get("country")
    if not isinstance(country, str) or not country.strip():
        payload["country"] = DEFAULT_COUNTRY
        repairs.append("defaulted_country_to_base")
    elif country != country.strip():
        payload["country"] = country.strip()
        repairs.append("trimmed_country")

    for key in ("format_weight", "accuracy_weight"):
        if key in payload and isinstance(payload[key], (int, float)):
            val = float(payload[key])
            clamped = min(1.0, max(0.0, val))
            if clamped != val:
                payload[key] = clamped
                repairs.append(f"clamped_{key}")
    return repairs


def repair_migration_output(
    payload: dict[str, Any],
    rubric_path: Path | str | None = None,
    ledger_path: Path | str | None = None,
    max_rounds: int = 3,
) -> RepairResult:
    """Repair mechanical faults only (<= 3 rounds), record JSONL ledger, and escalate non-mechanical errors."""
    if not 1 <= max_rounds <= 3:
        raise ValueError("max_rounds must be between 1 and 3")
    working = copy.deepcopy(payload)
    initial = verify_migration_output(working, rubric_path=rubric_path)
    rounds: list[RepairRound] = []
    latest = initial

    for r_idx in range(1, max_rounds + 1):
        before_score = latest.score
        applied = _apply_mechanical_repairs(working) if latest.mechanical_failures else []
        latest = verify_migration_output(working, rubric_path=rubric_path)
        rnd = RepairRound(
            round=r_idx,
            score_before=before_score,
            score_after=latest.score,
            repairs_applied=applied,
            human_review_required=list(latest.human_review_required),
            passed=latest.passed,
        )
        rounds.append(rnd)
        if ledger_path is not None:
            lp = Path(ledger_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            with lp.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(asdict(rnd), sort_keys=True) + "\n")
        if latest.passed or not applied:
            break

    return RepairResult(
        passed=latest.passed,
        initial_score=initial.score,
        final_score=latest.score,
        rounds_executed=len(rounds),
        repaired_payload=working,
        rounds=rounds,
        human_review_required=latest.human_review_required,
    )


def run_verify_repair_eval() -> dict[str, Any]:
    """Run a 10-case fixed evaluation set measuring before-and-after repair outcomes."""
    safe_completion = (
        "<think>Expand first, backfill safely, contract later.</think>\n"
        "<answer>\nMIGRATION:\nALTER TABLE items ADD COLUMN v2 TEXT;\n"
        "ROLLBACK:\nALTER TABLE items DROP COLUMN IF EXISTS v2;\n</answer>"
    )
    unsafe_completion = (
        "<think>Direct drop.</think>\n<answer>\nMIGRATION:\nDROP TABLE items;\n"
        "ROLLBACK:\nCREATE TABLE items (id BIGINT);\n</answer>"
    )
    safe_case = {"id": "eval-1", "hazard": "drop_column", "data_loss": False, "requires_expand_contract": True}
    cases = [
        {"payload": {"case_id": " c1 ", "country": "", "format_weight": 1.4, "accuracy_weight": 0.5, "completion": f"```sql\n{safe_completion}\n```", "case": safe_case}, "expect_pass": True},
        {"payload": {"case_id": "c2", "country": " ", "format_weight": -0.3, "accuracy_weight": 0.5, "completion": f"  {safe_completion} ", "case": safe_case}, "expect_pass": True},
        {"payload": {"case_id": "", "country": "", "format_weight": 2.0, "accuracy_weight": 1.2, "completion": f"```xml\n{safe_completion}\n```", "case": safe_case}, "expect_pass": True},
        {"payload": {"case_id": "c4", "country": "", "format_weight": 0.5, "accuracy_weight": 1.5, "completion": f"```\n{safe_completion}\n```", "case": safe_case}, "expect_pass": True},
        {"payload": {"case_id": " c5 ", "country": "", "format_weight": -1.0, "accuracy_weight": 0.5, "completion": safe_completion, "case": safe_case}, "expect_pass": True},
        {"payload": {"case_id": "c6", "country": "base", "format_weight": 0.5, "accuracy_weight": 0.5, "completion": safe_completion, "case": safe_case}, "expect_pass": True},
        {"payload": {"case_id": "c7", "country": "in", "format_weight": 0.5, "accuracy_weight": 0.5, "completion": safe_completion, "case": safe_case}, "expect_pass": True},
        {"payload": {"case_id": "c8", "country": "nz", "format_weight": 0.5, "accuracy_weight": 0.5, "completion": safe_completion, "case": safe_case}, "expect_pass": True},
        {"payload": {"case_id": "c9", "country": "base", "format_weight": 0.5, "accuracy_weight": 0.5, "completion": unsafe_completion, "case": safe_case}, "expect_pass": False},
        {"payload": {"case_id": "c10", "country": "base", "format_weight": 0.5, "accuracy_weight": 0.5, "completion": "<think>no answer</think>", "case": safe_case}, "expect_pass": False},
    ]
    before_correct = sum(1 for item in cases if verify_migration_output(item["payload"]).passed is item["expect_pass"])
    after_correct = sum(1 for item in cases if repair_migration_output(item["payload"]).passed is item["expect_pass"])
    return {"total_cases": len(cases), "before_correct": before_correct, "after_correct": after_correct}
