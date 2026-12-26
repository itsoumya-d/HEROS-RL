# SPDX-License-Identifier: MIT
"""Unit tests for heros_rl.initiative_gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from heros_rl import (
    GovernancePolicy,
    InitiativeGateError,
    InitiativeSpec,
    evaluate_batch,
    evaluate_initiative_gate,
    load_initiatives_from_json,
    run_initiative_eval_suite,
)


def _spec(**overrides) -> InitiativeSpec:
    base = dict(
        initiative_id="init-001", business_unit="fx-desk",
        problem_statement="Summarize pre-trade inquiry notes",
        stage="production", data_tier="confidential",
        expected_monthly_value_cents=1_000_000, build_cost_cents=6_000_000,
        baseline_score=0.60, candidate_score=0.75, p95_latency_ms=500.0,
        data_sources=("oms-feed",), human_review_approved=True,
        has_audit_trail=True, has_rollback_plan=True,
        data_residency_approved=True, model_version="v1.0",
    )
    base.update(overrides)
    return InitiativeSpec(**base)


class InitiativeGateTests(unittest.TestCase):
    def test_normal_case_approves_prod_and_poc(self) -> None:
        prod = evaluate_initiative_gate(_spec())
        self.assertEqual(prod.verdict, "APPROVE_PROD")
        self.assertEqual(prod.annual_roi_bps, 10000)
        self.assertEqual(prod.payback_days, 180)
        self.assertEqual(prod.failed_gates, ())

        poc = evaluate_initiative_gate(_spec(stage="poc", data_tier="internal", has_audit_trail=False, has_rollback_plan=False, human_review_approved=False, data_residency_approved=False, model_version=""))
        self.assertEqual(poc.verdict, "APPROVE_POC")

    def test_empty_input_rejected(self) -> None:
        with self.assertRaises(InitiativeGateError):
            evaluate_initiative_gate(_spec(initiative_id="   "))
        with self.assertRaises(InitiativeGateError):
            evaluate_initiative_gate(_spec(data_sources=()))
        with self.assertRaises(InitiativeGateError):
            evaluate_batch([])

    def test_malformed_input_rejected(self) -> None:
        with self.assertRaises(InitiativeGateError):
            evaluate_initiative_gate(_spec(build_cost_cents=0))
        with self.assertRaises(InitiativeGateError):
            evaluate_initiative_gate(_spec(expected_monthly_value_cents=True))  # type: ignore[arg-type]
        with self.assertRaises(InitiativeGateError):
            evaluate_initiative_gate(_spec(candidate_score=1.2))
        with self.assertRaises(InitiativeGateError):
            evaluate_initiative_gate(_spec(p95_latency_ms=float("nan")))
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(InitiativeGateError):
                load_initiatives_from_json(bad)

    def test_boundary_values_exact_thresholds(self) -> None:
        policy = GovernancePolicy(min_roi_bps=10000, min_eval_lift=0.05, max_p95_latency_ms=2000.0, max_payback_days=180)
        exact = evaluate_initiative_gate(
            _spec(candidate_score=0.65, p95_latency_ms=2000.0), policy=policy
        )
        self.assertEqual(exact.verdict, "APPROVE_PROD")

        over_lat = evaluate_initiative_gate(
            _spec(candidate_score=0.65, p95_latency_ms=2000.1), policy=policy
        )
        self.assertEqual(over_lat.verdict, "REJECT_UNVIABLE")
        self.assertIn("max_latency", over_lat.failed_gates)

    def test_dependency_failure_raises_clear_error(self) -> None:
        def timeout_checker(_src: str) -> dict:
            raise TimeoutError("catalog timed out")

        with self.assertRaisesRegex(InitiativeGateError, "oms-feed.*timed out"):
            evaluate_initiative_gate(_spec(), readiness_checker=timeout_checker)

        with self.assertRaisesRegex(InitiativeGateError, "malformed payload"):
            evaluate_initiative_gate(_spec(), readiness_checker=lambda _s: {"ok": True})

        with self.assertRaisesRegex(InitiativeGateError, "not found"):
            load_initiatives_from_json(Path("/nonexistent/initiatives.json"))

        held = evaluate_initiative_gate(_spec(), readiness_checker=lambda _s: {"ready": False, "reason": "stale"})
        self.assertEqual(held.verdict, "HOLD_GOVERNANCE")
        self.assertIn("source_ready:oms-feed", held.failed_gates)

    def test_invariant_restricted_data_never_approved_without_governance(self) -> None:
        for tier in ("confidential", "restricted"):
            for flag in ("human_review_approved", "data_residency_approved", "has_audit_trail", "has_rollback_plan"):
                res = evaluate_initiative_gate(_spec(data_tier=tier, **{flag: False}))
                self.assertNotEqual(res.verdict, "APPROVE_PROD", f"{tier} passed without {flag}")

    def test_fixed_eval_suite_improves_accuracy(self) -> None:
        report = run_initiative_eval_suite()
        self.assertEqual(report["total"], 12)
        self.assertLess(report["baseline_correct"], report["gated_correct"])
        self.assertEqual(report["gated_correct"], 12)


if __name__ == "__main__":
    unittest.main()
