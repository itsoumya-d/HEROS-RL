import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from heros_rl import (
    load_rubric,
    repair_migration_output,
    run_verify_repair_eval,
    verify_migration_output,
)

SAFE_COMPLETION = (
    "<think>Use expand-and-contract by adding a nullable column first.</think>\n"
    "<answer>\n"
    "MIGRATION:\n"
    "ALTER TABLE users ADD COLUMN legacy_note_v2 TEXT;\n"
    "ROLLBACK:\n"
    "ALTER TABLE users DROP COLUMN IF EXISTS legacy_note_v2;\n"
    "</answer>"
)

SAFE_CASE = {
    "id": "heros-mig-0001",
    "hazard": "drop_column",
    "data_loss": False,
    "requires_expand_contract": True,
}


class VerifyRepairLoopTest(unittest.TestCase):
    def test_mechanical_broken_fixture_repairs_and_passes(self) -> None:
        broken = {
            "case_id": "  heros-mig-0001  ",
            "country": "",
            "format_weight": 1.45,
            "accuracy_weight": -0.2,
            "completion": f"```xml\n  {SAFE_COMPLETION}  \n```",
            "case": dict(SAFE_CASE),
        }
        before = verify_migration_output(broken)
        self.assertFalse(before.passed)
        self.assertEqual(before.score, 55)

        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "repair_ledger.jsonl"
            repaired = repair_migration_output(broken, ledger_path=ledger)
            self.assertTrue(repaired.passed)
            self.assertEqual(repaired.final_score, 100)
            self.assertGreaterEqual(repaired.rounds_executed, 1)
            self.assertLessEqual(repaired.rounds_executed, 3)
            self.assertEqual(repaired.repaired_payload["case_id"], "heros-mig-0001")
            self.assertEqual(repaired.repaired_payload["country"], "base")
            self.assertEqual(repaired.repaired_payload["format_weight"], 1.0)
            self.assertEqual(repaired.repaired_payload["accuracy_weight"], 0.0)
            self.assertEqual(repaired.human_review_required, [])
            lines = [json.loads(ln) for ln in ledger.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(lines), repaired.rounds_executed)

    def test_non_mechanical_destructive_sql_reported_and_left_alone(self) -> None:
        unsafe_completion = (
            "<think>Drop table directly.</think>\n"
            "<answer>\n"
            "MIGRATION:\n"
            "DROP TABLE users;\n"
            "ROLLBACK:\n"
            "CREATE TABLE users (id BIGINT);\n"
            "</answer>"
        )
        unsafe = {
            "case_id": "heros-mig-0002",
            "country": "base",
            "format_weight": 0.5,
            "accuracy_weight": 0.5,
            "completion": unsafe_completion,
            "case": dict(SAFE_CASE),
        }
        sql_hash_before = hashlib.sha256(unsafe_completion.encode("utf-8")).hexdigest()
        res = repair_migration_output(unsafe)
        sql_hash_after = hashlib.sha256(res.repaired_payload["completion"].encode("utf-8")).hexdigest()
        self.assertEqual(sql_hash_before, sql_hash_after)
        self.assertFalse(res.passed)
        self.assertIn("safe_migration_audit", res.human_review_required)

    def test_empty_and_malformed_inputs_raise_clear_errors(self) -> None:
        with self.assertRaises(ValueError):
            verify_migration_output({})
        with self.assertRaises(ValueError):
            verify_migration_output({"completion": 123, "case": "not-a-dict"})
        with self.assertRaises(FileNotFoundError):
            load_rubric(Path("/nonexistent/rubric.json"))

    def test_boundary_max_rounds_and_threshold(self) -> None:
        with self.assertRaises(ValueError):
            repair_migration_output({"case_id": "x", "completion": SAFE_COMPLETION, "case": SAFE_CASE}, max_rounds=4)
        with self.assertRaises(ValueError):
            repair_migration_output({"case_id": "x", "completion": SAFE_COMPLETION, "case": SAFE_CASE}, max_rounds=0)
        boundary_ok = verify_migration_output(
            {
                "case_id": "x",
                "country": "base",
                "format_weight": 1.0,
                "accuracy_weight": 0.0,
                "completion": SAFE_COMPLETION,
                "case": SAFE_CASE,
            }
        )
        self.assertEqual(boundary_ok.score, 100)
        self.assertTrue(boundary_ok.passed)

    def test_fixed_eval_benchmark_before_and_after(self) -> None:
        summary = run_verify_repair_eval()
        self.assertEqual(summary["total_cases"], 10)
        self.assertEqual(summary["before_correct"], 5)
        self.assertEqual(summary["after_correct"], 10)

    def test_invariant_ledger_lines_and_sql_preservation(self) -> None:
        rubric = load_rubric()
        self.assertEqual(sum(c["weight"] for c in rubric["checks"]), 100)
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "inv.jsonl"
            res = repair_migration_output(
                {"case_id": "id1", "country": "base", "format_weight": 0.5, "accuracy_weight": 0.5, "completion": SAFE_COMPLETION, "case": SAFE_CASE},
                ledger_path=ledger,
            )
            self.assertEqual(res.rounds_executed, 1)
            self.assertEqual(len(ledger.read_text(encoding="utf-8").splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
