# SPDX-License-Identifier: MIT
"""Unit tests for public-sector data expansion & PoV governance gate."""

import unittest

from heros_rl.pov_discovery import (
    DiscoveryBackendError,
    WorkloadSpec,
    evaluate_pov_readiness,
    measure_pov_coverage_benchmark,
)


def _valid_workload(**overrides) -> WorkloadSpec:
    base = {
        "name": "public-health-telemetry-pov",
        "sql_statements": ("CREATE TABLE health_metrics (id BIGINT, region TEXT);",),
        "data_classification": "restricted",
        "residency_region": "ap-southeast-1",
        "encryption_enabled": True,
        "rbac_roles": ("PUBLIC_SECTOR_ANALYST",),
        "audit_retention_days": 365,
        "pii_columns": ("patient_token", "postal_code"),
        "masked_columns": ("patient_token", "postal_code"),
        "monthly_credit_budget": 500.0,
        "estimated_monthly_credits": 350.0,
    }
    base.update(overrides)
    return WorkloadSpec(**base)


class TestPovDiscovery(unittest.TestCase):
    def test_normal_compliant_workload_passes_all_8_controls(self):
        report = evaluate_pov_readiness(_valid_workload(), country="sg")
        self.assertEqual(report.controls_checked, 8)
        self.assertEqual(report.controls_passed, 8)
        self.assertTrue(report.ready_for_production)
        self.assertEqual(len(report.evidence_sha256), 64)
        self.assertEqual(report.to_dict()["controls_total"], 8)

    def test_empty_input_raises_clear_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_pov_readiness(_valid_workload(name="   "))
        with self.assertRaises(ValueError):
            evaluate_pov_readiness(_valid_workload(sql_statements=()))

    def test_malformed_input_raises_clear_value_error(self):
        with self.assertRaises(ValueError):
            evaluate_pov_readiness(_valid_workload(data_classification="top_secret_invalid"))
        with self.assertRaises(ValueError):
            evaluate_pov_readiness(_valid_workload(monthly_credit_budget=0.0))
        with self.assertRaises(ValueError):
            evaluate_pov_readiness(_valid_workload(audit_retention_days=-5))

    def test_boundary_retention_and_finops_budget_thresholds(self):
        self.assertTrue(evaluate_pov_readiness(_valid_workload(audit_retention_days=365, estimated_monthly_credits=500.0), country="sg").ready_for_production)
        fail_ret = evaluate_pov_readiness(_valid_workload(audit_retention_days=364), country="sg")
        self.assertFalse(fail_ret.ready_for_production)
        self.assertFalse(next(r for r in fail_ret.results if r.control_id == "GOV-06").passed)
        fail_fin = evaluate_pov_readiness(_valid_workload(estimated_monthly_credits=500.01), country="sg")
        self.assertFalse(fail_fin.ready_for_production)
        self.assertFalse(next(r for r in fail_fin.results if r.control_id == "FIN-08").passed)

    def test_dependency_probe_failure_raises_discovery_backend_error(self):
        def failing_probe(_name: str):
            raise TimeoutError("warehouse metadata RPC timed out after 5s")

        with self.assertRaises(DiscoveryBackendError) as ctx:
            evaluate_pov_readiness(_valid_workload(), catalog_probe=failing_probe)
        self.assertIn("timed out", str(ctx.exception))
        with self.assertRaises(DiscoveryBackendError):
            evaluate_pov_readiness(_valid_workload(), catalog_probe=lambda _: {"status": "bad"})

    def test_property_order_invariant_evidence_hash_and_violation_detection(self):
        w1 = _valid_workload(rbac_roles=("ROLE_A", "ROLE_B"), pii_columns=("email", "phone"), masked_columns=("phone", "email"))
        w2 = _valid_workload(rbac_roles=("ROLE_B", "ROLE_A"), pii_columns=("phone", "email"), masked_columns=("email", "phone"))
        r1 = evaluate_pov_readiness(w1, country="sg")
        r2 = evaluate_pov_readiness(w2, country="sg")
        self.assertEqual(r1.evidence_sha256, r2.evidence_sha256)
        self.assertEqual(r1.controls_checked, r1.controls_total)
        unsafe = evaluate_pov_readiness(
            _valid_workload(sql_statements=("DROP TABLE citizen_grants;",), residency_region="us-east-1", rbac_roles=("ACCOUNTADMIN",), masked_columns=("patient_token",)),
            country="sg",
        )
        self.assertEqual({r.control_id for r in unsafe.results if not r.passed}, {"GOV-02", "GOV-03", "GOV-05", "GOV-07"})

    def test_benchmark_reports_zero_to_eight_coverage(self):
        stats = measure_pov_coverage_benchmark()
        self.assertEqual(stats["before_checked"], 0)
        self.assertEqual(stats["after_checked"], 8)
        self.assertEqual(stats["summary"], "0/8 -> 8/8")


if __name__ == "__main__":
    unittest.main()
