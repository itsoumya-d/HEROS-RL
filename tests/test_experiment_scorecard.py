# SPDX-License-Identifier: MIT
import json
import tempfile
import unittest
from pathlib import Path

from heros_rl.experiment_scorecard import (
    ExperimentError,
    ExperimentSpec,
    GuardrailMetric,
    VariantStats,
    analyze_experiment,
    evaluate_experiment_suite,
    load_experiments_from_json,
    render_scorecard_markdown,
)


class ExperimentScorecardTests(unittest.TestCase):
    def test_normal_launch_and_markdown_dashboard(self) -> None:
        spec = ExperimentSpec(
            experiment_id="timing-v2",
            team="assist-platform",
            control=VariantStats("control", 5000, 500),
            treatment=VariantStats("treatment", 5000, 620),
            overlapping_experiments=("copy-v1",),
        )
        decision = analyze_experiment(spec)
        self.assertEqual(decision.decision, "LAUNCH")
        self.assertGreater(decision.uplift_abs, 0.02)
        self.assertLess(decision.p_value, 0.05)
        self.assertIn("concurrent overlap: copy-v1", decision.warnings[0])

        md = render_scorecard_markdown([decision])
        self.assertIn("# Experiment Scorecard", md)
        self.assertIn("**LAUNCH**", md)
        self.assertIn("`timing-v2`", md)

    def test_empty_input_raises_experiment_error(self) -> None:
        with self.assertRaises(ExperimentError):
            analyze_experiment(ExperimentSpec("", "team", VariantStats("c", 100, 10), VariantStats("t", 100, 12)))
        with self.assertRaises(ExperimentError):
            render_scorecard_markdown([])
        with tempfile.TemporaryDirectory() as tmp:
            empty_json = Path(tmp) / "empty.json"
            empty_json.write_text("[]", encoding="utf-8")
            with self.assertRaises(ExperimentError):
                load_experiments_from_json(empty_json)

    def test_malformed_inputs_rejected_cleanly(self) -> None:
        with self.assertRaises(ExperimentError):
            analyze_experiment(ExperimentSpec("bad-conv", "team", VariantStats("c", 10, 11), VariantStats("t", 10, 5)))
        with self.assertRaises(ExperimentError):
            analyze_experiment(ExperimentSpec("bad-alpha", "team", VariantStats("c", 100, 10), VariantStats("t", 100, 12), alpha=0.9))
        with self.assertRaises(ExperimentError):
            analyze_experiment(
                ExperimentSpec("bad-split", "team", VariantStats("c", 100, 10), VariantStats("t", 100, 12), expected_treatment_share=1.0)
            )
        with self.assertRaises(ExperimentError):
            analyze_experiment(
                ExperimentSpec(
                    "bad-guard", "team", VariantStats("c", 100, 10), VariantStats("t", 100, 12),
                    guardrails=(GuardrailMetric("lat", 10.0, 12.0, -1.0, higher_is_better=False),),
                )
            )

    def test_boundary_values_min_exposures_and_guardrail_equality(self) -> None:
        exact_guard = ExperimentSpec(
            experiment_id="guard-eq",
            team="core",
            control=VariantStats("c", 1000, 100),
            treatment=VariantStats("t", 1000, 160),
            min_exposures=1000,
            guardrails=(GuardrailMetric("p95_ms", 100.0, 110.0, 10.0, higher_is_better=False),),
        )
        self.assertEqual(analyze_experiment(exact_guard).decision, "LAUNCH")

        one_short = ExperimentSpec(
            experiment_id="short-1",
            team="core",
            control=VariantStats("c", 999, 100),
            treatment=VariantStats("t", 1000, 160),
            min_exposures=1000,
        )
        self.assertEqual(analyze_experiment(one_short).decision, "HOLD_UNDERPOWERED")

        zero_conv = analyze_experiment(
            ExperimentSpec("zero-c", "core", VariantStats("c", 500, 0), VariantStats("t", 500, 0))
        )
        self.assertIsNone(zero_conv.uplift_rel)
        self.assertEqual(zero_conv.decision, "ITERATE")

    def test_dependency_failures_missing_file_bad_json_and_timeout(self) -> None:
        with self.assertRaises(ExperimentError):
            load_experiments_from_json(Path("/nonexistent_dir_xyz/specs.json"))
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.json"
            bad.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(ExperimentError):
                load_experiments_from_json(bad)
            ok = Path(tmp) / "ok.json"
            ok.write_text(json.dumps([{"experiment_id": "loaded-1", "team": "assist", "control": {"name": "c", "exposures": 500, "conversions": 50}, "treatment": {"name": "t", "exposures": 500, "conversions": 80}}]), encoding="utf-8")
            self.assertEqual(analyze_experiment(load_experiments_from_json(ok)[0]).decision, "LAUNCH")
        ticks = iter([0.0, 2.0])
        with self.assertRaises(ExperimentError):
            analyze_experiment(ExperimentSpec("slow", "core", VariantStats("c", 1000, 100), VariantStats("t", 1000, 140)), timeout_seconds=0.5, clock=lambda: next(ticks))

    def test_property_swap_antisymmetry_and_bounded_probabilities(self) -> None:
        fwd = analyze_experiment(ExperimentSpec("p1", "core", VariantStats("c", 2000, 220), VariantStats("t", 2000, 290)))
        rev = analyze_experiment(ExperimentSpec("p1", "core", VariantStats("t", 2000, 290), VariantStats("c", 2000, 220)))
        self.assertAlmostEqual(fwd.uplift_abs, -rev.uplift_abs, places=12)
        self.assertAlmostEqual(fwd.z_score, -rev.z_score, places=12)
        self.assertAlmostEqual(fwd.p_value, rev.p_value, places=12)
        self.assertTrue(0.0 <= fwd.p_value <= 1.0)
        self.assertTrue(0.0 <= fwd.srm_p_value <= 1.0)

    def test_fixed_12_case_eval_suite(self) -> None:
        summary = evaluate_experiment_suite()
        self.assertEqual(summary["total_cases"], 12)
        self.assertLess(summary["naive_correct"], summary["scorecard_correct"])
        self.assertEqual(summary["scorecard_correct"], 12)


if __name__ == "__main__":
    unittest.main()
