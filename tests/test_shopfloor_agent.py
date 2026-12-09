# SPDX-License-Identifier: MIT
"""Unit tests for shop-floor AI workflow planning and continuous eval gates."""

import math
import unittest

from heros_rl.shopfloor_agent import (
    IncidentRecord,
    ShopfloorBackendError,
    ShopfloorFeatureSpec,
    WorkInstructionStep,
    evaluate_shopfloor_suite,
    plan_shopfloor_workflow,
)


def _valid_spec(**overrides) -> ShopfloorFeatureSpec:
    base = {
        "feature_name": "incident-root-cause-copilot",
        "stack_target": "hybrid",
        "work_instructions": (
            WorkInstructionStep(
                step_id="STEP-01",
                title="Check coolant pressure",
                instruction="Verify primary coolant line reads >= 4.2 bar before reset.",
                requires_signoff=True,
                safety_critical=True,
            ),
        ),
        "sql_migrations": ("ALTER TABLE work_orders ADD COLUMN ai_hint TEXT;",),
        "incidents": (
            IncidentRecord("INC-101", "CNC-04", "Clogged filter valve", (0.95, 0.25, 0.0)),
            IncidentRecord("INC-102", "CNC-09", "Sensor drift", (0.20, 0.85, 0.45)),
        ),
        "query_embedding": (1.0, 0.2, 0.0),
        "erp_context": {"plant": "DE-MAIN", "line_id": "LINE-03", "work_order": "WO-4410"},
        "latency_budget_ms": 1500.0,
        "max_cost_usd": 0.05,
    }
    base.update(overrides)
    return ShopfloorFeatureSpec(**base)


class TestShopfloorAgent(unittest.TestCase):
    def test_normal_workflow_passes_all_gates_and_ranks_nearest_incident(self):
        result = plan_shopfloor_workflow(_valid_spec())
        self.assertTrue(result.production_ready)
        self.assertEqual(result.checks_passed, 6)
        self.assertEqual(result.checks_total, 6)
        self.assertEqual(result.top_incident_id, "INC-101")
        self.assertEqual(len(result.evidence_sha256), 64)
        self.assertTrue(result.to_dict()["production_ready"])

    def test_empty_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            plan_shopfloor_workflow(_valid_spec(feature_name="   "))
        with self.assertRaises(ValueError):
            plan_shopfloor_workflow(_valid_spec(work_instructions=()))
        with self.assertRaises(ValueError):
            plan_shopfloor_workflow(
                _valid_spec(incidents=(IncidentRecord("INC-1", "", "Fault", (1.0, 0.0)),), query_embedding=(1.0, 0.0))
            )

    def test_malformed_stack_target_and_vector_errors_raise_value_error(self):
        for kw in (
            {"stack_target": "legacy-cobol"},
            {"query_embedding": (1.0, 0.0)},
            {"incidents": (IncidentRecord("INC-1", "M-1", "Fault", (math.nan, 1.0, 0.0)),), "query_embedding": (1.0, 0.0, 0.0)},
            {"incidents": (IncidentRecord("INC-1", "M-1", "Fault", (0.0, 0.0, 0.0)),), "query_embedding": (1.0, 0.0, 0.0)},
        ):
            with self.assertRaises(ValueError):
                plan_shopfloor_workflow(_valid_spec(**kw))

    def test_boundary_latency_and_cost_budget_slo_gates(self):
        self.assertTrue(plan_shopfloor_workflow(_valid_spec(latency_budget_ms=166.0, max_cost_usd=0.0045)).production_ready)
        over_latency = plan_shopfloor_workflow(_valid_spec(latency_budget_ms=165.99))
        self.assertFalse(over_latency.production_ready)
        self.assertIn("Latency", over_latency.findings[0])
        over_cost = plan_shopfloor_workflow(_valid_spec(max_cost_usd=0.0044))
        self.assertFalse(over_cost.production_ready)
        self.assertIn("Cost", over_cost.findings[0])

    def test_model_probe_timeout_and_bad_response_raise_backend_error(self):
        def timeout_probe(_payload):
            raise TimeoutError("Azure OpenAI endpoint timed out after 5s")

        with self.assertRaises(ShopfloorBackendError) as ctx:
            plan_shopfloor_workflow(_valid_spec(), model_probe=timeout_probe)
        self.assertIn("timed out", str(ctx.exception))
        with self.assertRaises(ShopfloorBackendError):
            plan_shopfloor_workflow(_valid_spec(), model_probe=lambda _: {"status": "error"})

    def test_property_order_invariance_and_destructive_sql_blocking(self):
        inc_a = IncidentRecord("INC-101", "CNC-04", "Clogged filter", (0.95, 0.25, 0.0))
        inc_b = IncidentRecord("INC-102", "CNC-09", "Sensor drift", (0.20, 0.85, 0.45))
        r1 = plan_shopfloor_workflow(_valid_spec(incidents=(inc_a, inc_b)))
        r2 = plan_shopfloor_workflow(_valid_spec(incidents=(inc_b, inc_a)))
        self.assertEqual(r1.evidence_sha256, r2.evidence_sha256)
        self.assertEqual(r1.top_incident_id, r2.top_incident_id)
        unsafe = plan_shopfloor_workflow(
            _valid_spec(
                sql_migrations=("DROP TABLE incident_history;",),
                work_instructions=(WorkInstructionStep("S-2", "Restart", "Reset servo.", False, True),),
            )
        )
        self.assertFalse(unsafe.production_ready)
        self.assertEqual(len(unsafe.findings), 2)

    def test_continuous_eval_suite_measures_before_to_after_gain(self):
        metrics = evaluate_shopfloor_suite()
        self.assertEqual(metrics["total"], 12)
        self.assertEqual(metrics["before_passed"], 6)
        self.assertEqual(metrics["after_passed"], 12)
        self.assertGreater(metrics["after_passed"], metrics["before_passed"])
