"""Enterprise API integration, citation grounding, RBAC, and HITL gate."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Callable, Mapping, Sequence


class ApiGroundingError(ValueError):
    """Typed error raised with a machine-readable stage on invalid input or API failure."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


@dataclass(frozen=True)
class ApiIntegrationPolicy:
    min_confidence: float = 0.75
    max_latency_ms: float = 1500.0
    max_cost_cents: int = 25
    require_citation_match: bool = True
    require_hitl_for_mutations: bool = True


@dataclass(frozen=True)
class GroundedActionRequest:
    request_id: str
    action_name: str
    mutates_state: bool
    required_scope: str
    granted_scopes: tuple[str, ...]
    output_payload: Mapping[str, object]
    required_keys: tuple[str, ...]
    retrieved_doc_ids: tuple[str, ...]
    confidence: float
    latency_ms: float
    cost_cents: int
    human_approved: bool = False


@dataclass(frozen=True)
class ApiGroundingDecision:
    request_id: str
    allowed: bool
    findings: tuple[str, ...]
    audit_digest: str
    api_response: Mapping[str, object] | None = None


def _is_finite_num(v: object) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))


def _validate(req: GroundedActionRequest, policy: ApiIntegrationPolicy) -> None:
    if not isinstance(req, GroundedActionRequest) or not isinstance(policy, ApiIntegrationPolicy):
        raise ApiGroundingError("malformed_input", "request and policy must be typed dataclass instances.")
    if not (isinstance(req.request_id, str) and req.request_id.strip()):
        raise ApiGroundingError("empty_input", "request_id must be non-empty.")
    if not (isinstance(req.action_name, str) and req.action_name.strip()):
        raise ApiGroundingError("empty_input", "action_name must be non-empty.")
    if not (isinstance(req.required_keys, Sequence) and not isinstance(req.required_keys, (str, bytes)) and len(req.required_keys) > 0):
        raise ApiGroundingError("empty_input", "required_keys must be non-empty.")
    if not isinstance(req.output_payload, Mapping):
        raise ApiGroundingError("malformed_input", "output_payload must be a mapping.")
    if not _is_finite_num(req.confidence) or not (0.0 <= float(req.confidence) <= 1.0):
        raise ApiGroundingError("malformed_input", f"confidence must be finite in [0, 1], got {req.confidence!r}.")
    if not _is_finite_num(req.latency_ms) or float(req.latency_ms) < 0.0:
        raise ApiGroundingError("malformed_input", f"latency_ms must be finite >= 0, got {req.latency_ms!r}.")
    if isinstance(req.cost_cents, bool) or not isinstance(req.cost_cents, int) or req.cost_cents < 0:
        raise ApiGroundingError("malformed_input", f"cost_cents must be a non-negative int, got {req.cost_cents!r}.")


def _digest(req: GroundedActionRequest, findings: Sequence[str]) -> str:
    payload = {
        "request_id": req.request_id,
        "action_name": req.action_name,
        "mutates_state": req.mutates_state,
        "required_scope": req.required_scope,
        "granted_scopes": sorted(set(req.granted_scopes)),
        "required_keys": sorted(set(req.required_keys)),
        "retrieved_doc_ids": sorted(set(req.retrieved_doc_ids)),
        "output_keys": sorted(str(k) for k in req.output_payload.keys()),
        "citation_id": str(req.output_payload.get("citation_id", "")),
        "confidence": round(float(req.confidence), 6),
        "latency_ms": round(float(req.latency_ms), 4),
        "cost_cents": req.cost_cents,
        "human_approved": req.human_approved,
        "findings": sorted(findings),
    }
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("utf-8")).hexdigest()


def evaluate_api_grounding(
    request: GroundedActionRequest,
    policy: ApiIntegrationPolicy | None = None,
    api_executor: Callable[[GroundedActionRequest], Mapping[str, object]] | None = None,
) -> ApiGroundingDecision:
    """Validate structured AI outputs, citations, RBAC scopes, HITL, and call an API safely."""
    cfg = policy if policy is not None else ApiIntegrationPolicy()
    _validate(request, cfg)
    findings: list[str] = []

    if request.required_scope and request.required_scope not in request.granted_scopes:
        findings.append("MISSING_SCOPE")

    for key in request.required_keys:
        val = request.output_payload.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            findings.append(f"MISSING_KEY:{key}")

    if cfg.require_citation_match:
        cit = request.output_payload.get("citation_id")
        if not isinstance(cit, str) or not cit.strip() or cit not in request.retrieved_doc_ids:
            findings.append("UNGROUNDED_CITATION")

    if cfg.require_hitl_for_mutations and request.mutates_state and not request.human_approved:
        findings.append("HITL_REQUIRED")
    if float(request.confidence) + 1e-12 < cfg.min_confidence:
        findings.append("LOW_CONFIDENCE")
    if float(request.latency_ms) > cfg.max_latency_ms + 1e-12:
        findings.append("LATENCY_BREACH")
    if request.cost_cents > cfg.max_cost_cents:
        findings.append("COST_BREACH")

    sorted_findings = tuple(sorted(set(findings)))
    allowed = len(sorted_findings) == 0
    response: Mapping[str, object] | None = None
    if allowed and api_executor is not None:
        try:
            response = api_executor(request)
        except Exception as exc:
            raise ApiGroundingError("api_failed", f"enterprise API call failed for {request.action_name}: {exc}") from exc

    return ApiGroundingDecision(
        request_id=request.request_id,
        allowed=allowed,
        findings=sorted_findings,
        audit_digest=_digest(request, sorted_findings),
        api_response=response,
    )


def run_api_grounding_eval() -> dict[str, int]:
    """Compare non-empty output baseline vs full API grounding gate on 12 cases."""
    def mk(**kw: object) -> GroundedActionRequest:
        d = dict(
            request_id="r", action_name="kb.read", mutates_state=False, required_scope="kb:read",
            granted_scopes=("kb:read",), output_payload={"summary": "ok", "citation_id": "d1"},
            required_keys=("summary", "citation_id"), retrieved_doc_ids=("d1",),
            confidence=0.9, latency_ms=200.0, cost_cents=3, human_approved=False,
        )
        d.update(kw)
        return GroundedActionRequest(**d)  # type: ignore[arg-type]

    cases = [
        (mk(), True),
        (mk(granted_scopes=("other:read",)), False),
        (mk(output_payload={"summary": "ok"}), False),
        (mk(output_payload={"summary": " ", "citation_id": "d1"}), False),
        (mk(output_payload={"summary": "ok", "citation_id": "d-fake"}), False),
        (mk(retrieved_doc_ids=()), False),
        (mk(mutates_state=True, human_approved=False), False),
        (mk(mutates_state=True, human_approved=True), True),
        (mk(confidence=0.5), False),
        (mk(latency_ms=2500.0), False),
        (mk(cost_cents=50), False),
        (mk(action_name="kb.write", mutates_state=True, required_scope="kb:write", granted_scopes=("kb:read", "kb:write"), human_approved=True), True),
    ]
    naive_ok = sum(1 for r, exp in cases if bool(r.output_payload.get("summary")) == exp)
    gate_ok = sum(1 for r, exp in cases if evaluate_api_grounding(r).allowed == exp)
    return {"total": len(cases), "naive_correct": naive_ok, "gate_correct": gate_ok}


if __name__ == "__main__":
    print(json.dumps(run_api_grounding_eval()))
