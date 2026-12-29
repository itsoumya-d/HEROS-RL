"""Tests for enterprise API grounding and human-approval integration gate."""

from __future__ import annotations

import unittest

from heros_rl.api_grounding_gate import (
    ApiGroundingError,
    ApiIntegrationPolicy,
    GroundedActionRequest,
    evaluate_api_grounding,
    run_api_grounding_eval,
)


def _req(**kw: object) -> GroundedActionRequest:
    defaults = dict(
        request_id="req-1",
        action_name="ticket.lookup",
        mutates_state=False,
        required_scope="tickets:read",
        granted_scopes=("tickets:read",),
        output_payload={"summary": "Reset VPN token", "citation_id": "doc-42"},
        required_keys=("summary", "citation_id"),
        retrieved_doc_ids=("doc-42", "doc-99"),
        confidence=0.88,
        latency_ms=180.0,
        cost_cents=2,
        human_approved=False,
    )
    defaults.update(kw)
    return GroundedActionRequest(**defaults)  # type: ignore[arg-type]


class TestApiGroundingGate(unittest.TestCase):
    def test_normal_case_approves_grounded_read_action(self) -> None:
        rep = evaluate_api_grounding(_req(), ApiIntegrationPolicy())
        self.assertTrue(rep.allowed)
        self.assertEqual(rep.findings, ())
        self.assertEqual(len(rep.audit_digest), 64)

    def test_empty_input_raises_typed_error(self) -> None:
        for bad in (_req(request_id=""), _req(action_name=" "), _req(required_keys=())):
            with self.assertRaises(ApiGroundingError) as ctx:
                evaluate_api_grounding(bad)
            self.assertEqual(ctx.exception.stage, "empty_input")

    def test_malformed_input_raises_typed_error(self) -> None:
        for bad in (_req(confidence=1.4), _req(latency_ms=-5.0), _req(cost_cents=-1), _req(confidence=float("nan"))):
            with self.assertRaises(ApiGroundingError) as ctx:
                evaluate_api_grounding(bad)
            self.assertEqual(ctx.exception.stage, "malformed_input")

    def test_boundary_thresholds_exact_confidence_latency_and_cost(self) -> None:
        policy = ApiIntegrationPolicy(min_confidence=0.80, max_latency_ms=500.0, max_cost_cents=10)
        ok = evaluate_api_grounding(_req(confidence=0.80, latency_ms=500.0, cost_cents=10), policy)
        self.assertTrue(ok.allowed)
        low = evaluate_api_grounding(_req(confidence=0.79), policy)
        self.assertFalse(low.allowed)
        self.assertIn("LOW_CONFIDENCE", low.findings)

    def test_api_executor_failure_raises_typed_error(self) -> None:
        def failing_api(_req: GroundedActionRequest) -> dict[str, object]:
            raise TimeoutError("upstream enterprise API timed out")

        with self.assertRaises(ApiGroundingError) as ctx:
            evaluate_api_grounding(_req(), api_executor=failing_api)
        self.assertEqual(ctx.exception.stage, "api_failed")

    def test_property_digest_invariance_and_mutating_requires_hitl(self) -> None:
        a = evaluate_api_grounding(_req(granted_scopes=("a", "tickets:read"), retrieved_doc_ids=("doc-99", "doc-42")))
        b = evaluate_api_grounding(_req(granted_scopes=("tickets:read", "a"), retrieved_doc_ids=("doc-42", "doc-99")))
        self.assertEqual(a.audit_digest, b.audit_digest)
        unapproved = evaluate_api_grounding(_req(action_name="ticket.close", mutates_state=True, human_approved=False))
        self.assertFalse(unapproved.allowed)
        self.assertIn("HITL_REQUIRED", unapproved.findings)
        approved = evaluate_api_grounding(_req(action_name="ticket.close", mutates_state=True, human_approved=True))
        self.assertTrue(approved.allowed)

    def test_eval_suite_achieves_12_of_12(self) -> None:
        s = run_api_grounding_eval()
        self.assertEqual((s["total"], s["gate_correct"]), (12, 12))
        self.assertLess(s["naive_correct"], s["gate_correct"])


if __name__ == "__main__":
    unittest.main()
