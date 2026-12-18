# SPDX-License-Identifier: MIT
import json
import tempfile
import unittest
from pathlib import Path

from heros_rl.tenant_governance import (
    ActorContext,
    TenantFeatureSpec,
    TenantGovernanceError,
    authorize_and_audit_feature,
    evaluate_governance_suite,
    verify_audit_chain,
)


class TenantGovernanceTests(unittest.TestCase):
    def test_normal_authorized_tenant_migration_writes_chained_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "audit.jsonl"
            actor = ActorContext("user-1", "acme_sg", ("operator",))
            spec = TenantFeatureSpec(
                feature_name="ledger-index",
                operation="execute_migration",
                target_tenant_id="acme_sg",
                sql_statements=(
                    "ALTER TABLE orders ENABLE ROW LEVEL SECURITY;",
                    "CREATE INDEX CONCURRENTLY idx_orders_t ON orders (tenant_id) WHERE tenant_id = 'acme_sg';",
                ),
            )
            res = authorize_and_audit_feature(actor, spec, audit_sink_path=ledger)
            self.assertTrue(res.allowed)
            self.assertEqual(res.reason_codes, ())
            self.assertTrue(ledger.exists())
            rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual(len(rows), 1)
            self.assertTrue(verify_audit_chain(rows))

    def test_empty_input_raises_governance_error(self) -> None:
        with self.assertRaises(TenantGovernanceError):
            authorize_and_audit_feature(ActorContext("", "acme_sg", ("operator",)), TenantFeatureSpec("f", "read", "acme_sg", ("SELECT 1 WHERE tenant_id = 'acme_sg';",)))
        with self.assertRaises(TenantGovernanceError):
            authorize_and_audit_feature(ActorContext("u1", "acme_sg", ("operator",)), TenantFeatureSpec("f", "read", "acme_sg", ()))

    def test_malformed_tenant_id_or_sql_rejected(self) -> None:
        with self.assertRaises(TenantGovernanceError):
            authorize_and_audit_feature(
                ActorContext("u1", "BAD TENANT!!", ("operator",)),
                TenantFeatureSpec("f", "read", "BAD TENANT!!", ("SELECT 1;",)),
            )
        with self.assertRaises(TenantGovernanceError):
            authorize_and_audit_feature(
                ActorContext("u1", "acme_sg", ("operator",)),
                TenantFeatureSpec("f", "unknown_op", "acme_sg", ("SELECT 1;",)),
            )

    def test_boundary_tenant_length_and_role_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "audit.jsonl"
            # Boundary 2-char tenant succeeds for developer proposing a migration
            dev = ActorContext("u2", "aa", ("developer",))
            ok_spec = TenantFeatureSpec(
                "add-col", "propose_migration", "aa", ("ALTER TABLE items ADD COLUMN tag TEXT WHERE tenant_id = 'aa';",)
            )
            self.assertTrue(authorize_and_audit_feature(dev, ok_spec, audit_sink_path=ledger).allowed)
            # Developer attempting execute_migration is denied and audited
            deny_spec = TenantFeatureSpec(
                "add-col", "execute_migration", "aa", ("ALTER TABLE items ENABLE ROW LEVEL SECURITY;",)
            )
            denied = authorize_and_audit_feature(dev, deny_spec, audit_sink_path=ledger)
            self.assertFalse(denied.allowed)
            self.assertIn("AUTHZ_ROLE_DENIED", denied.reason_codes)
            # Boundary 64-char tenant (>63) rejected cleanly
            with self.assertRaises(TenantGovernanceError):
                authorize_and_audit_feature(ActorContext("u2", "a" * 64, ("admin",)), ok_spec, audit_sink_path=ledger)

    def test_audit_sink_failure_fails_closed(self) -> None:
        actor = ActorContext("u1", "acme_sg", ("operator",))
        spec = TenantFeatureSpec("f", "read", "acme_sg", ("SELECT id FROM orders WHERE tenant_id = 'acme_sg';",))

        def broken_writer(_: dict[str, object]) -> None:
            raise OSError("disk full")

        with self.assertRaises(TenantGovernanceError):
            authorize_and_audit_feature(actor, spec, audit_writer=broken_writer)

        missing_parent = Path("/nonexistent_heros_dir_xyz/sub/audit.jsonl")
        with self.assertRaises(TenantGovernanceError):
            authorize_and_audit_feature(actor, spec, audit_sink_path=missing_parent)

    def test_property_hash_chain_detects_tampering_and_blocks_cross_tenant_misuse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "audit.jsonl"
            actor = ActorContext("u1", "tenant_alpha", ("admin",))
            cases = [
                TenantFeatureSpec("x-tenant", "read", "tenant_beta", ("SELECT * FROM orders WHERE tenant_id = 'tenant_beta';",)),
                TenantFeatureSpec("rls-off", "execute_migration", "tenant_alpha", ("ALTER TABLE orders DISABLE ROW LEVEL SECURITY;",)),
                TenantFeatureSpec("cross-sql", "read", "tenant_alpha", ("SELECT * FROM orders WHERE tenant_id = 'tenant_beta';",)),
                TenantFeatureSpec("bulk-copy", "read", "tenant_alpha", ("COPY orders TO '/tmp/leak.csv';",)),
            ]
            for sp in cases:
                dec = authorize_and_audit_feature(actor, sp, audit_sink_path=ledger)
                self.assertFalse(dec.allowed, msg=f"expected deny for {sp.feature_name}")
            rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual(len(rows), 4)
            self.assertTrue(verify_audit_chain(rows))
            rows[1]["allowed"] = True
            self.assertFalse(verify_audit_chain(rows))

    def test_evaluate_governance_suite_before_after_score(self) -> None:
        summary = evaluate_governance_suite()
        self.assertEqual(summary["total_cases"], 12)
        self.assertLess(summary["baseline_correct"], summary["governed_correct"])
        self.assertEqual(summary["governed_correct"], 12)


if __name__ == "__main__":
    unittest.main()
