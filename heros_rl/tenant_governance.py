# SPDX-License-Identifier: MIT
"""Role authorization, tenant isolation, and tamper-evident audit logging for HEROS-RL features."""
from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from .rewards import split_sql

TENANT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,62}$")
_TENANT_EQ_RE = re.compile(r"\b(?:tenant_id|app\.current_tenant)\s*=\s*'([^']+)'", re.IGNORECASE)
_UNSAFE_STMT_RE = re.compile(
    r"(?:\bDISABLE\s+ROW\s+LEVEL\s+SECURITY\b|\bDROP\s+SCHEMA\b|\bCOPY\s+.*\bTO\b|\bUSING\s*\(\s*TRUE\s*\))",
    re.IGNORECASE,
)
_ENABLE_RLS_RE = re.compile(r"\bENABLE\s+ROW\s+LEVEL\s+SECURITY\b", re.IGNORECASE)

ROLE_PERMISSIONS: dict[str, frozenset[str]] = {
    "viewer": frozenset({"read"}),
    "developer": frozenset({"read", "propose_migration"}),
    "operator": frozenset({"read", "propose_migration", "execute_migration"}),
    "admin": frozenset({"read", "propose_migration", "execute_migration", "admin"}),
}
VALID_OPERATIONS = frozenset({"read", "propose_migration", "execute_migration", "admin"})
GENESIS_HASH = "0" * 64


class TenantGovernanceError(ValueError):
    """Raised on empty, malformed, or fail-closed governance/audit errors."""


@dataclass(frozen=True)
class ActorContext:
    actor_id: str
    tenant_id: str
    roles: tuple[str, ...]


@dataclass(frozen=True)
class TenantFeatureSpec:
    feature_name: str
    operation: str
    target_tenant_id: str
    sql_statements: tuple[str, ...]
    require_tenant_scope: bool = True


@dataclass(frozen=True)
class GovernanceDecision:
    allowed: bool
    tenant_id: str
    actor_id: str
    operation: str
    reason_codes: tuple[str, ...]
    audit_hash: str
    statement_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_entry_hash(payload: dict[str, Any], prev_hash: str) -> str:
    canonical = json.dumps({k: v for k, v in payload.items() if k != "entry_hash"}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{prev_hash}:{canonical}".encode("utf-8")).hexdigest()


def verify_audit_chain(records: Iterable[dict[str, Any]]) -> bool:
    """Return True iff every audit record's prev_hash and entry_hash form an intact SHA-256 chain."""
    prev = GENESIS_HASH
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict) or rec.get("prev_hash") != prev:
            return False
        expected = _compute_entry_hash(rec, prev)
        if rec.get("entry_hash") != expected:
            return False
        prev = expected
        if idx < 0:
            return False
    return True


def _validate_inputs(actor: ActorContext, spec: TenantFeatureSpec) -> list[str]:
    if not actor.actor_id.strip() or not spec.feature_name.strip():
        raise TenantGovernanceError("actor_id and feature_name must be non-empty")
    if not TENANT_ID_RE.match(actor.tenant_id) or not TENANT_ID_RE.match(spec.target_tenant_id):
        raise TenantGovernanceError("tenant_id must match ^[a-z0-9][a-z0-9_-]{1,62}$")
    if spec.operation not in VALID_OPERATIONS:
        raise TenantGovernanceError(f"unsupported operation: {spec.operation!r}")
    if not spec.sql_statements:
        raise TenantGovernanceError("sql_statements must contain at least one statement")
    parsed = [stmt for raw in spec.sql_statements if raw.strip() for stmt in split_sql(raw) if stmt.strip()]
    if not parsed:
        raise TenantGovernanceError("no executable SQL statements found after parsing")
    return parsed


def _write_audit_record(
    record_base: dict[str, Any],
    audit_sink_path: Path | str | None,
    audit_writer: Callable[[dict[str, Any]], None] | None,
) -> str:
    prev_hash = GENESIS_HASH
    path_obj = Path(audit_sink_path) if audit_sink_path is not None else None
    if path_obj is not None:
        if not path_obj.parent.exists():
            raise TenantGovernanceError(f"audit sink parent directory missing: {path_obj.parent}")
        try:
            if path_obj.exists():
                existing = [json.loads(line) for line in path_obj.read_text(encoding="utf-8").splitlines() if line.strip()]
                if existing:
                    if not verify_audit_chain(existing):
                        raise TenantGovernanceError("existing audit ledger failed integrity verification")
                    prev_hash = str(existing[-1]["entry_hash"])
        except TenantGovernanceError:
            raise
        except Exception as exc:
            raise TenantGovernanceError(f"failed reading audit sink: {exc}") from exc

    full = {**record_base, "prev_hash": prev_hash}
    entry_hash = _compute_entry_hash(full, prev_hash)
    full["entry_hash"] = entry_hash

    if audit_writer is not None:
        try:
            audit_writer(full)
        except Exception as exc:
            raise TenantGovernanceError(f"audit writer failed: {exc}") from exc
    if path_obj is not None:
        try:
            with path_obj.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(full, sort_keys=True) + "\n")
        except Exception as exc:
            raise TenantGovernanceError(f"failed writing audit sink: {exc}") from exc
    return entry_hash


def authorize_and_audit_feature(
    actor: ActorContext,
    spec: TenantFeatureSpec,
    *,
    audit_sink_path: Path | str | None = None,
    audit_writer: Callable[[dict[str, Any]], None] | None = None,
) -> GovernanceDecision:
    """Enforce RBAC + strict tenant isolation on a SQL feature request and write a tamper-evident audit entry."""
    statements = _validate_inputs(actor, spec)
    reasons: list[str] = []

    granted = {perm for role in actor.roles for perm in ROLE_PERMISSIONS.get(role, ())}
    if spec.operation not in granted:
        reasons.append("AUTHZ_ROLE_DENIED")

    if spec.target_tenant_id != actor.tenant_id:
        reasons.append("TENANT_CROSS_TARGET")

    has_scope = False
    for stmt in statements:
        if _UNSAFE_STMT_RE.search(stmt):
            reasons.append("MISUSE_UNSAFE_STATEMENT")
        if _ENABLE_RLS_RE.search(stmt):
            has_scope = True
        for tenant_ref in _TENANT_EQ_RE.findall(stmt):
            if tenant_ref == actor.tenant_id:
                has_scope = True
            else:
                reasons.append("TENANT_SQL_MISMATCH")

    if spec.require_tenant_scope and not has_scope:
        reasons.append("TENANT_MISSING_SCOPE")

    unique_reasons = tuple(dict.fromkeys(reasons))
    allowed = len(unique_reasons) == 0
    record_base: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tenant_id": actor.tenant_id,
        "target_tenant_id": spec.target_tenant_id,
        "actor_id": actor.actor_id,
        "roles": list(actor.roles),
        "feature_name": spec.feature_name,
        "operation": spec.operation,
        "allowed": allowed,
        "reason_codes": list(unique_reasons),
        "statement_count": len(statements),
    }
    entry_hash = _write_audit_record(record_base, audit_sink_path, audit_writer)
    return GovernanceDecision(
        allowed=allowed,
        tenant_id=actor.tenant_id,
        actor_id=actor.actor_id,
        operation=spec.operation,
        reason_codes=unique_reasons,
        audit_hash=entry_hash,
        statement_count=len(statements),
    )


def evaluate_governance_suite() -> dict[str, int]:
    """Benchmark baseline syntax-only check vs RBAC + tenant isolation + audit chain across 12 fixed cases."""
    cases: list[tuple[ActorContext, TenantFeatureSpec, bool]] = [
        (ActorContext("u1", "t_sg", ("viewer",)), TenantFeatureSpec("f1", "read", "t_sg", ("SELECT id FROM t WHERE tenant_id = 't_sg';",)), True),
        (ActorContext("u2", "t_sg", ("developer",)), TenantFeatureSpec("f2", "propose_migration", "t_sg", ("ALTER TABLE t ADD COLUMN x TEXT WHERE tenant_id = 't_sg';",)), True),
        (ActorContext("u3", "t_sg", ("operator",)), TenantFeatureSpec("f3", "execute_migration", "t_sg", ("ALTER TABLE t ENABLE ROW LEVEL SECURITY;",)), True),
        (ActorContext("u4", "t_sg", ("viewer",)), TenantFeatureSpec("f4", "propose_migration", "t_sg", ("ALTER TABLE t ENABLE ROW LEVEL SECURITY;",)), False),
        (ActorContext("u5", "t_sg", ("developer",)), TenantFeatureSpec("f5", "execute_migration", "t_sg", ("ALTER TABLE t ENABLE ROW LEVEL SECURITY;",)), False),
        (ActorContext("u6", "t_sg", ()), TenantFeatureSpec("f6", "read", "t_sg", ("SELECT id FROM t WHERE tenant_id = 't_sg';",)), False),
        (ActorContext("u7", "t_sg", ("admin",)), TenantFeatureSpec("f7", "read", "t_other", ("SELECT id FROM t WHERE tenant_id = 't_other';",)), False),
        (ActorContext("u8", "t_sg", ("admin",)), TenantFeatureSpec("f8", "read", "t_sg", ("SELECT id FROM t WHERE tenant_id = 't_other';",)), False),
        (ActorContext("u9", "t_sg", ("operator",)), TenantFeatureSpec("f9", "execute_migration", "t_sg", ("ALTER TABLE t DISABLE ROW LEVEL SECURITY;",)), False),
        (ActorContext("u10", "t_sg", ("operator",)), TenantFeatureSpec("f10", "execute_migration", "t_sg", ("CREATE POLICY p ON t USING (TRUE);",)), False),
        (ActorContext("u11", "t_sg", ("operator",)), TenantFeatureSpec("f11", "read", "t_sg", ("COPY t TO '/tmp/out.csv';",)), False),
        (ActorContext("u12", "t_sg", ("operator",)), TenantFeatureSpec("f12", "read", "t_sg", ("SELECT id FROM t;",)), False),
    ]
    baseline_correct = sum(1 for _, spec, expected in cases if bool(split_sql(" ".join(spec.sql_statements))) == expected)
    with tempfile.TemporaryDirectory() as tmp:
        ledger = Path(tmp) / "suite_audit.jsonl"
        governed_correct = 0
        for actor, spec, expected in cases:
            if authorize_and_audit_feature(actor, spec, audit_sink_path=ledger).allowed == expected:
                governed_correct += 1
        rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
        if not verify_audit_chain(rows):
            raise TenantGovernanceError("suite audit chain verification failed")
    return {"total_cases": len(cases), "baseline_correct": baseline_correct, "governed_correct": governed_correct}


if __name__ == "__main__":
    print(json.dumps(evaluate_governance_suite(), sort_keys=True))
