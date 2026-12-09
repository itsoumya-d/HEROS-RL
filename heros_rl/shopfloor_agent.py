# SPDX-License-Identifier: MIT
"""Shop-floor AI workflow planner, pgvector grounding check, and continuous eval gate."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Callable

from .rewards import split_sql

ALLOWED_STACK_TARGETS = frozenset({
    "typescript-angular-node",
    "postgresql-pgvector",
    "azure-openai-langgraph",
    "hybrid",
})
_DANGEROUS_SQL_PREFIXES = ("DROP ", "TRUNCATE ", "DELETE FROM ", "SET NOT NULL")
_REQUIRED_ERP_KEYS = ("plant", "line_id", "work_order")


class ShopfloorBackendError(RuntimeError):
    """Raised when an external LLM, agent, or vector store probe fails."""


@dataclass(frozen=True)
class WorkInstructionStep:
    """Single executable step inside a shop-floor work instruction."""

    step_id: str
    title: str
    instruction: str
    requires_signoff: bool = False
    safety_critical: bool = False


@dataclass(frozen=True)
class IncidentRecord:
    """Historical machine incident paired with an embedding vector."""

    incident_id: str
    machine_id: str
    root_cause: str
    embedding: tuple[float, ...]
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ShopfloorFeatureSpec:
    """End-to-end shop-floor AI feature specification evaluated before release."""

    feature_name: str
    stack_target: str
    work_instructions: tuple[WorkInstructionStep, ...]
    sql_migrations: tuple[str, ...] = ()
    incidents: tuple[IncidentRecord, ...] = ()
    query_embedding: tuple[float, ...] = ()
    erp_context: dict[str, str] | None = None
    latency_budget_ms: float = 1500.0
    max_cost_usd: float = 0.05


@dataclass(frozen=True)
class ShopfloorEvalResult:
    """Production readiness and retrieval diagnostics for a shop-floor workflow."""

    feature_name: str
    production_ready: bool
    checks_passed: int
    checks_total: int
    top_incident_id: str | None
    avg_retrieval_score: float
    estimated_latency_ms: float
    estimated_cost_usd: float
    findings: tuple[str, ...]
    evidence_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def _cosine_similarity(vec_a: tuple[float, ...], vec_b: tuple[float, ...]) -> float:
    if len(vec_a) != len(vec_b):
        raise ValueError(f"Embedding dimension mismatch: {len(vec_a)} != {len(vec_b)}")
    if any(not math.isfinite(v) for v in (*vec_a, *vec_b)):
        raise ValueError("Embedding vectors must contain finite floats only.")
    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(y * y for y in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("Embedding vectors must have non-zero L2 norm.")
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(vec_a, vec_b)) / (norm_a * norm_b)))


def _validate_spec(spec: ShopfloorFeatureSpec) -> None:
    if not spec.feature_name or not spec.feature_name.strip():
        raise ValueError("feature_name must be a non-empty string.")
    if spec.stack_target not in ALLOWED_STACK_TARGETS:
        raise ValueError(f"Unsupported stack_target: {spec.stack_target!r}")
    if not spec.work_instructions:
        raise ValueError("work_instructions must include at least one step.")
    if any(not s.step_id.strip() or not s.instruction.strip() for s in spec.work_instructions):
        raise ValueError("Every WorkInstructionStep requires non-empty step_id and instruction.")
    if not math.isfinite(spec.latency_budget_ms) or spec.latency_budget_ms <= 0:
        raise ValueError("latency_budget_ms must be a positive finite number.")
    if not math.isfinite(spec.max_cost_usd) or spec.max_cost_usd <= 0:
        raise ValueError("max_cost_usd must be a positive finite number.")
    expected_dim = len(spec.query_embedding) if spec.query_embedding else None
    for inc in spec.incidents:
        if not inc.incident_id.strip() or not inc.machine_id.strip() or not inc.embedding:
            raise ValueError(f"Incident {inc.incident_id!r} requires non-empty id, machine_id, and embedding.")
        if expected_dim is None:
            expected_dim = len(inc.embedding)
        elif len(inc.embedding) != expected_dim:
            raise ValueError(f"Incident {inc.incident_id} embedding dim {len(inc.embedding)} != {expected_dim}.")


def _audit_sql_migrations(statements: tuple[str, ...]) -> list[str]:
    return [
        f"Unsafe PostgreSQL migration statement without expand/contract: {stmt[:60]}"
        for raw in statements
        for stmt in split_sql(raw)
        if any(p in " ".join(stmt.upper().split()) for p in _DANGEROUS_SQL_PREFIXES)
    ]


def _rank_incidents(
    incidents: tuple[IncidentRecord, ...], query_embedding: tuple[float, ...]
) -> tuple[str | None, float]:
    if not incidents:
        return None, 0.0
    if not query_embedding:
        return incidents[0].incident_id, 0.0
    scored = sorted(
        ((_cosine_similarity(query_embedding, inc.embedding), inc.incident_id) for inc in incidents),
        key=lambda item: (-item[0], item[1]),
    )
    return scored[0][1], round(sum(score for score, _ in scored) / len(scored), 4)


def plan_shopfloor_workflow(
    spec: ShopfloorFeatureSpec,
    *,
    model_probe: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    prototype_only: bool = False,
) -> ShopfloorEvalResult:
    """Evaluate and plan a shop-floor AI workflow from prototype constraints to production gates."""
    _validate_spec(spec)
    top_id, avg_score = _rank_incidents(spec.incidents, spec.query_embedding)
    if prototype_only:
        payload = {"feature": spec.feature_name, "mode": "prototype", "top": top_id}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        ready = bool(spec.work_instructions) and (not spec.incidents or avg_score >= 0.0)
        return ShopfloorEvalResult(
            feature_name=spec.feature_name,
            production_ready=ready,
            checks_passed=1 if ready else 0,
            checks_total=1,
            top_incident_id=top_id,
            avg_retrieval_score=avg_score,
            estimated_latency_ms=120.0,
            estimated_cost_usd=0.005,
            findings=(),
            evidence_sha256=digest,
        )

    findings: list[str] = _audit_sql_migrations(spec.sql_migrations)
    erp_ok = bool(spec.erp_context and all(str(spec.erp_context.get(k, "")).strip() for k in _REQUIRED_ERP_KEYS))
    if not erp_ok:
        findings.append("Missing required ERP/MES context keys: plant, line_id, work_order.")
    signoff_ok = all((not s.safety_critical) or s.requires_signoff for s in spec.work_instructions)
    if not signoff_ok:
        findings.append("Safety-critical work instruction must require operator signoff.")
    retrieval_ok = (not spec.incidents) or (bool(spec.query_embedding) and top_id is not None and avg_score >= 0.5)
    if not retrieval_ok:
        findings.append(f"pgvector incident retrieval score {avg_score} below 0.5 threshold.")

    latency_ms = 140.0 + 18.0 * len(spec.work_instructions) + 4.0 * len(spec.incidents)
    cost_usd = round(0.003 + 0.0015 * len(spec.work_instructions), 5)
    if model_probe is not None:
        try:
            resp = model_probe({"feature_name": spec.feature_name, "steps": len(spec.work_instructions), "top_incident": top_id})
        except Exception as exc:
            raise ShopfloorBackendError(f"Model probe failed for {spec.feature_name}: {exc}") from exc
        if not isinstance(resp, dict) or resp.get("status") != "ok":
            raise ShopfloorBackendError(f"Invalid model probe response: {resp!r}")
        latency_ms = float(resp.get("latency_ms", latency_ms))
        cost_usd = float(resp.get("cost_usd", cost_usd))

    if latency_ms > spec.latency_budget_ms:
        findings.append(f"Latency {latency_ms:.1f}ms exceeds budget {spec.latency_budget_ms:.1f}ms.")
    if cost_usd > spec.max_cost_usd:
        findings.append(f"Cost ${cost_usd:.4f} exceeds budget ${spec.max_cost_usd:.4f}.")

    checks = (not _audit_sql_migrations(spec.sql_migrations), erp_ok, signoff_ok, retrieval_ok, latency_ms <= spec.latency_budget_ms, cost_usd <= spec.max_cost_usd)
    passed = sum(1 for c in checks if c)
    canonical = {
        "feature": spec.feature_name,
        "stack": spec.stack_target,
        "steps": sorted(s.step_id for s in spec.work_instructions),
        "incidents": sorted(i.incident_id for i in spec.incidents),
        "erp": dict(sorted((spec.erp_context or {}).items())),
        "findings": sorted(findings),
    }
    digest = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
    return ShopfloorEvalResult(
        feature_name=spec.feature_name,
        production_ready=len(findings) == 0,
        checks_passed=passed,
        checks_total=len(checks),
        top_incident_id=top_id,
        avg_retrieval_score=avg_score,
        estimated_latency_ms=round(latency_ms, 2),
        estimated_cost_usd=round(cost_usd, 5),
        findings=tuple(findings),
        evidence_sha256=digest,
    )


def evaluate_shopfloor_suite(
    model_probe: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure detection accuracy across 12 deterministic valid and hazardous shop-floor specs."""
    good_erp = {"plant": "DE-01", "line_id": "L-04", "work_order": "WO-9001"}
    good_inc = (IncidentRecord("INC-1", "M-10", "Spindle coolant pressure drop", (1.0, 0.2, 0.0)),)
    safe_step = (WorkInstructionStep("S-1", "Inspect valve", "Verify manifold pressure.", True, True),)
    cases: list[tuple[ShopfloorFeatureSpec, bool]] = [
        (ShopfloorFeatureSpec(f"pass-{i}", "hybrid", safe_step, ("ALTER TABLE logs ADD COLUMN tag TEXT;",), good_inc, (1.0, 0.2, 0.0), good_erp), True)
        for i in range(6)
    ] + [
        (ShopfloorFeatureSpec("unsafe-drop", "postgresql-pgvector", safe_step, ("DROP TABLE audit_logs;",), good_inc, (1.0, 0.2, 0.0), good_erp), False),
        (ShopfloorFeatureSpec("unsafe-trunc", "postgresql-pgvector", safe_step, ("TRUNCATE incidents;",), good_inc, (1.0, 0.2, 0.0), good_erp), False),
        (ShopfloorFeatureSpec("missing-erp", "azure-openai-langgraph", safe_step, (), good_inc, (1.0, 0.2, 0.0), {"plant": "DE-01"}), False),
        (ShopfloorFeatureSpec("no-signoff", "typescript-angular-node", (WorkInstructionStep("S-9", "Override interlock", "Bypass door sensor.", False, True),), (), good_inc, (1.0, 0.2, 0.0), good_erp), False),
        (ShopfloorFeatureSpec("low-retrieval", "hybrid", safe_step, (), (IncidentRecord("INC-2", "M-11", "Belt slip", (0.0, 1.0, 0.0)),), (1.0, 0.0, 0.0), good_erp), False),
        (ShopfloorFeatureSpec("slow-slo", "hybrid", safe_step, (), good_inc, (1.0, 0.2, 0.0), good_erp, latency_budget_ms=10.0), False),
    ]
    before_ok = sum(1 for spec, exp in cases if plan_shopfloor_workflow(spec, prototype_only=True).production_ready == exp)
    after_ok = sum(1 for spec, exp in cases if plan_shopfloor_workflow(spec, model_probe=model_probe, prototype_only=False).production_ready == exp)
    return {"before_passed": before_ok, "after_passed": after_ok, "total": len(cases)}
