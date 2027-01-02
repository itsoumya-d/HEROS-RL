"""Tests for production LLM failure-mode evaluation and observability gate."""

from __future__ import annotations

import unittest

from heros_rl.failure_mode_eval import (
    EvalPolicy,
    FailureModeEvalError,
    TraceRecord,
    evaluate_production_traces,
    evaluate_trace,
    run_failure_mode_eval,
)


def _ok_trace(**overrides: object) -> TraceRecord:
    base: dict[str, object] = {
        "trace_id": "t-ok",
        "output_text": "Verified summary [src-1].",
        "output_keys": ("answer", "citations"),
        "retrieved_ids": ("src-1", "src-2"),
        "cited_ids": ("src-1",),
        "latency_ms": 450,
        "cost_microusd": 1200,
        "upstream_error": False,
        "used_fallback": False,
    }
    base.update(overrides)
    return TraceRecord(**base)  # type: ignore[arg-type]


class TestFailureModeEval(unittest.TestCase):
    def test_normal_passing_trace_and_valid_fallback(self) -> None:
        v = evaluate_trace(_ok_trace())
        self.assertEqual(v.verdict, "pass")
        self.assertEqual(v.failure_modes, ())

        fb = evaluate_trace(_ok_trace(trace_id="t-fb", upstream_error=True, used_fallback=True))
        self.assertEqual(fb.verdict, "degraded_fallback")
        self.assertEqual(fb.failure_modes, ())

    def test_empty_input_rejected(self) -> None:
        with self.assertRaises(FailureModeEvalError) as ctx:
            evaluate_production_traces([])
        self.assertEqual(ctx.exception.code, "EMPTY_INPUT")

        with self.assertRaises(FailureModeEvalError) as ctx2:
            evaluate_trace(_ok_trace(trace_id="   "))
        self.assertEqual(ctx2.exception.code, "EMPTY_INPUT")

    def test_malformed_inputs_rejected(self) -> None:
        with self.assertRaises(FailureModeEvalError) as ctx:
            evaluate_trace(_ok_trace(latency_ms=-1))
        self.assertEqual(ctx.exception.code, "MALFORMED_INPUT")

        with self.assertRaises(FailureModeEvalError) as ctx2:
            evaluate_trace(_ok_trace(cost_microusd=True))  # type: ignore[arg-type]
        self.assertEqual(ctx2.exception.code, "MALFORMED_INPUT")

        with self.assertRaises(FailureModeEvalError) as ctx3:
            evaluate_trace(_ok_trace(), policy=EvalPolicy(max_latency_ms=0, max_cost_microusd=100))
        self.assertEqual(ctx3.exception.code, "MALFORMED_INPUT")

    def test_boundary_values_latency_and_cost(self) -> None:
        policy = EvalPolicy(max_latency_ms=1000, max_cost_microusd=5000, required_keys=("answer", "citations"))
        self.assertEqual(evaluate_trace(_ok_trace(latency_ms=1000, cost_microusd=5000), policy).verdict, "pass")
        over_lat = evaluate_trace(_ok_trace(latency_ms=1001), policy)
        self.assertEqual(over_lat.verdict, "fail")
        self.assertIn("latency_breach", over_lat.failure_modes)
        over_cost = evaluate_trace(_ok_trace(cost_microusd=5001), policy)
        self.assertEqual(over_cost.verdict, "fail")
        self.assertIn("cost_breach", over_cost.failure_modes)

    def test_dependency_loader_failure_wrapped(self) -> None:
        def boom() -> list[TraceRecord]:
            raise TimeoutError("trace store timed out")

        with self.assertRaises(FailureModeEvalError) as ctx:
            evaluate_production_traces(trace_loader=boom)
        self.assertEqual(ctx.exception.code, "SOURCE_ERROR")

        with self.assertRaises(FailureModeEvalError) as ctx2:
            evaluate_production_traces(trace_loader=lambda: "not-a-list")  # type: ignore[arg-type,return-value]
        self.assertEqual(ctx2.exception.code, "SOURCE_ERROR")

    def test_hallucinated_citation_schema_and_fallback_failure_modes(self) -> None:
        bad = evaluate_trace(
            _ok_trace(
                output_text="   ",
                output_keys=("answer",),
                cited_ids=("src-999",),
                upstream_error=True,
                used_fallback=False,
            )
        )
        self.assertEqual(bad.verdict, "fail")
        for mode in ("empty_output", "schema_violation", "hallucinated_citation", "fallback_missing"):
            self.assertIn(mode, bad.failure_modes)

    def test_eval_suite_invariants_and_baseline_gain(self) -> None:
        summary = run_failure_mode_eval()
        self.assertEqual(summary["total_cases"], 12)
        self.assertEqual(summary["gate_matched"], 12)
        self.assertGreater(summary["gate_matched"], summary["baseline_matched"])
        self.assertEqual(summary["passed_count"] + summary["fallback_count"] + summary["failed_count"], 12)
        self.assertGreaterEqual(summary["pass_rate_bps"], 0)
        self.assertLessEqual(summary["pass_rate_bps"], 10000)


if __name__ == "__main__":
    unittest.main()
