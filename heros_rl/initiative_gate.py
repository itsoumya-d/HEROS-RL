# SPDX-License-Identifier: MIT
"""End-to-end AI initiative intake, ROI, readiness, and governance gate."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

VALID_DATA_TIERS = ("public", "internal", "confidential", "restricted")
RESTRICTED_TIERS = ("confidential", "restricted")
VALID_STAGES = ("poc", "production")


class InitiativeGateError(ValueError):
    """Raised when initiative inputs, files, or readiness backends fail."""


@dataclass(frozen=True)
class InitiativeSpec:
    initiative_id: str
    business_unit: str
    problem_statement: str
    stage: str
    data_tier: str
    expected_monthly_value_cents: int
    build_cost_cents: int
    baseline_score: float
    candidate_score: float
    p95_latency_ms: float
    data_sources: Tuple[str, ...]
    human_review_approved: bool = False
    has_audit_trail: bool = False
    has_rollback_plan: bool = False
    data_residency_approved: bool = False
    model_version: str = ""


@dataclass(frozen=True)
class GovernancePolicy:
    min_roi_bps: int = 10000  # 100% annualised return relative to build cost
    min_eval_lift: float = 0.05
    max_p95_latency_ms: float = 2000.0
    max_payback_days: int = 365


@dataclass(frozen=True)
class GateDecision:
    initiative_id: str
    verdict: str  # APPROVE_PROD | APPROVE_POC | HOLD_GOVERNANCE | REJECT_UNVIABLE
    annual_roi_bps: int
    payback_days: Optional[int]
    eval_lift: float
    failed_gates: Tuple[str, ...]
    remediations: Tuple[str, ...]


ReadinessChecker = Callable[[str], Dict[str, object]]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_spec(spec: InitiativeSpec) -> None:
    if not isinstance(spec, InitiativeSpec):
        raise InitiativeGateError("spec must be an InitiativeSpec instance.")
    for name in ("initiative_id", "business_unit", "problem_statement"):
        if not isinstance(getattr(spec, name), str) or not getattr(spec, name).strip():
            raise InitiativeGateError(f"{name} must be a non-empty string.")
    if spec.stage not in VALID_STAGES or spec.data_tier not in VALID_DATA_TIERS:
        raise InitiativeGateError("invalid stage or data_tier.")
    if not _is_int(spec.expected_monthly_value_cents) or spec.expected_monthly_value_cents < 0:
        raise InitiativeGateError("expected_monthly_value_cents must be a non-negative int.")
    if not _is_int(spec.build_cost_cents) or spec.build_cost_cents <= 0:
        raise InitiativeGateError("build_cost_cents must be a positive int.")
    for name in ("baseline_score", "candidate_score"):
        score = getattr(spec, name)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not (0.0 <= float(score) <= 1.0):
            raise InitiativeGateError(f"{name} must be a finite number in [0.0, 1.0].")
    lat = spec.p95_latency_ms
    if isinstance(lat, bool) or not isinstance(lat, (int, float)) or not math.isfinite(lat) or lat <= 0:
        raise InitiativeGateError("p95_latency_ms must be a finite positive number.")
    if not isinstance(spec.data_sources, tuple) or not spec.data_sources or any(not isinstance(s, str) or not s.strip() for s in spec.data_sources):
        raise InitiativeGateError("data_sources must be a non-empty tuple of non-empty source IDs.")


def _validate_policy(policy: GovernancePolicy) -> None:
    if not _is_int(policy.min_roi_bps) or policy.min_roi_bps < 0 or not _is_int(policy.max_payback_days) or policy.max_payback_days <= 0:
        raise InitiativeGateError("min_roi_bps must be >= 0 and max_payback_days must be > 0.")
    if not math.isfinite(policy.min_eval_lift) or policy.min_eval_lift < 0.0 or not math.isfinite(policy.max_p95_latency_ms) or policy.max_p95_latency_ms <= 0.0:
        raise InitiativeGateError("policy float thresholds must be finite and in range.")


def _check_sources(sources: Tuple[str, ...], checker: ReadinessChecker) -> List[Tuple[str, str]]:
    issues: List[Tuple[str, str]] = []
    for src in sources:
        try:
            payload = checker(src)
        except Exception as exc:
            raise InitiativeGateError(f"readiness check failed for '{src}': {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("ready"), bool):
            raise InitiativeGateError(f"readiness backend returned malformed payload for '{src}'.")
        if not payload["ready"]:
            reason = str(payload.get("reason") or "source unavailable")
            issues.append((f"source_ready:{src}", f"Make data source '{src}' ready: {reason}."))
    return issues


def evaluate_initiative_gate(
    spec: InitiativeSpec,
    policy: Optional[GovernancePolicy] = None,
    readiness_checker: Optional[ReadinessChecker] = None,
) -> GateDecision:
    """Score an AI initiative across business value, eval lift, SLA, and governance."""
    _validate_spec(spec)
    pol = policy or GovernancePolicy()
    _validate_policy(pol)

    annual_value_cents = spec.expected_monthly_value_cents * 12
    annual_roi_bps = ((annual_value_cents - spec.build_cost_cents) * 10000) // spec.build_cost_cents
    payback_days = (
        math.ceil((spec.build_cost_cents * 30) / spec.expected_monthly_value_cents)
        if spec.expected_monthly_value_cents > 0
        else None
    )
    eval_lift = round(float(spec.candidate_score) - float(spec.baseline_score), 6)

    viability_failures: List[Tuple[str, str]] = []
    if annual_roi_bps < pol.min_roi_bps:
        viability_failures.append(("min_roi", f"Annual ROI {annual_roi_bps} bps < {pol.min_roi_bps} bps."))
    if payback_days is None or payback_days > pol.max_payback_days:
        viability_failures.append(("max_payback", f"Payback {payback_days}d exceeds {pol.max_payback_days}d."))
    if eval_lift < pol.min_eval_lift:
        viability_failures.append(("min_eval_lift", f"Eval lift {eval_lift:.3f} < {pol.min_eval_lift:.3f}."))
    if float(spec.p95_latency_ms) > pol.max_p95_latency_ms:
        viability_failures.append(("max_latency", f"p95 latency {spec.p95_latency_ms}ms > {pol.max_p95_latency_ms}ms."))

    gov_failures: List[Tuple[str, str]] = []
    if readiness_checker is not None:
        gov_failures.extend(_check_sources(spec.data_sources, readiness_checker))
    is_restricted = spec.data_tier in RESTRICTED_TIERS
    if spec.stage == "production" or is_restricted:
        if is_restricted and not spec.data_residency_approved:
            gov_failures.append(("data_residency", "Approve data residency for confidential/restricted data."))
        if is_restricted and not spec.human_review_approved:
            gov_failures.append(("human_review", "Record human-in-the-loop sign-off for restricted data."))
        if spec.stage == "production":
            if not spec.has_audit_trail:
                gov_failures.append(("audit_trail", "Attach immutable audit-trail logging before production."))
            if not spec.has_rollback_plan:
                gov_failures.append(("rollback_plan", "Document and test a rollback plan before production."))
            if not spec.model_version.strip():
                gov_failures.append(("model_version", "Pin an explicit model_version before production."))

    all_failures = viability_failures + gov_failures
    if viability_failures:
        verdict = "REJECT_UNVIABLE"
    elif gov_failures:
        verdict = "HOLD_GOVERNANCE"
    elif spec.stage == "production":
        verdict = "APPROVE_PROD"
    else:
        verdict = "APPROVE_POC"

    return GateDecision(
        initiative_id=spec.initiative_id,
        verdict=verdict,
        annual_roi_bps=annual_roi_bps,
        payback_days=payback_days,
        eval_lift=eval_lift,
        failed_gates=tuple(k for k, _ in all_failures),
        remediations=tuple(m for _, m in all_failures),
    )


def load_initiatives_from_json(path: Path) -> List[InitiativeSpec]:
    """Load initiative specs from a JSON file list."""
    p = Path(path)
    if not p.is_file():
        raise InitiativeGateError(f"initiative file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InitiativeGateError(f"failed to parse initiative JSON '{p}': {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise InitiativeGateError("initiative JSON must be a non-empty list.")
    specs: List[InitiativeSpec] = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("data_sources"), list):
            raise InitiativeGateError("each initiative entry must be an object with a data_sources list.")
        specs.append(InitiativeSpec(**{**item, "data_sources": tuple(item["data_sources"])}))
    return specs


def evaluate_batch(
    specs: Iterable[InitiativeSpec],
    policy: Optional[GovernancePolicy] = None,
    readiness_checker: Optional[ReadinessChecker] = None,
) -> List[GateDecision]:
    items = list(specs)
    if not items:
        raise InitiativeGateError("initiatives batch cannot be empty.")
    return [evaluate_initiative_gate(s, policy=policy, readiness_checker=readiness_checker) for s in items]


def _fixture_suite() -> List[Tuple[InitiativeSpec, str]]:
    base = dict(
        business_unit="rates-desk", problem_statement="Automate quote triage",
        expected_monthly_value_cents=1_500_000, build_cost_cents=6_000_000,
        baseline_score=0.62, candidate_score=0.81, p95_latency_ms=420.0,
        data_sources=("oms-quotes",), human_review_approved=True,
        has_audit_trail=True, has_rollback_plan=True, data_residency_approved=True,
        model_version="qwen-1.5b-v1",
    )
    mk = lambda iid, expected, **kw: (InitiativeSpec(**{**base, "initiative_id": iid, "stage": kw.pop("stage", "production"), "data_tier": kw.pop("data_tier", "confidential"), **kw}), expected)
    return [
        mk("ok-prod", "APPROVE_PROD"),
        mk("ok-poc", "APPROVE_POC", stage="poc", data_tier="internal", has_audit_trail=False, has_rollback_plan=False, model_version="", human_review_approved=False, data_residency_approved=False),
        mk("no-audit", "HOLD_GOVERNANCE", has_audit_trail=False),
        mk("no-rollback", "HOLD_GOVERNANCE", has_rollback_plan=False),
        mk("no-hitl", "HOLD_GOVERNANCE", human_review_approved=False),
        mk("no-residency", "HOLD_GOVERNANCE", data_residency_approved=False),
        mk("no-version", "HOLD_GOVERNANCE", model_version=""),
        mk("low-roi", "REJECT_UNVIABLE", expected_monthly_value_cents=700_000),
        mk("slow-payback", "REJECT_UNVIABLE", expected_monthly_value_cents=400_000, build_cost_cents=5_000_000),
        mk("weak-lift", "REJECT_UNVIABLE", candidate_score=0.65),
        mk("high-latency", "REJECT_UNVIABLE", p95_latency_ms=2500.0),
        mk("zero-value", "REJECT_UNVIABLE", expected_monthly_value_cents=0),
    ]


def run_initiative_eval_suite() -> Dict[str, object]:
    """Compare a naive approve-if-non-empty baseline against evaluate_initiative_gate."""
    cases = _fixture_suite()
    naive_correct = sum(1 for spec, exp in cases if ("APPROVE_PROD" if spec.stage == "production" else "APPROVE_POC") == exp)
    gated_correct = sum(1 for spec, exp in cases if evaluate_initiative_gate(spec).verdict == exp)
    return {"total": len(cases), "baseline_correct": naive_correct, "gated_correct": gated_correct}


if __name__ == "__main__":
    print(json.dumps(run_initiative_eval_suite(), indent=2))
