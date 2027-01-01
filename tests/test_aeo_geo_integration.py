from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_DIR = ROOT / "integrations" / "aeo_geo"
FIXTURES = ADAPTER_DIR / "fixtures"
sys.path.insert(0, str(ADAPTER_DIR))

import adapter  # noqa: E402


class TestAeoGeoIntegration(unittest.TestCase):
    def test_normal_batch_matches_all_ten_cases(self) -> None:
        result = adapter.evaluate_batch(
            FIXTURES / "batch.json",
            FIXTURES / "packs",
            FIXTURES / "rubric.json",
        )
        self.assertEqual(result["plans_in"], 10)
        self.assertEqual(result["plans_approved"], 2)
        self.assertEqual(result["plans_blocked"], 8)
        self.assertEqual(result["baseline_matched"], 2)
        self.assertEqual(result["matched"], 10)

    def test_empty_batch_returns_zero_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_path = Path(tmp) / "empty.json"
            empty_path.write_text(json.dumps({"cases": []}), encoding="utf-8")
            result = adapter.evaluate_batch(empty_path, FIXTURES / "packs", FIXTURES / "rubric.json")
        self.assertEqual(result["plans_in"], 0)
        self.assertEqual(result["plans_approved"], 0)
        self.assertEqual(result["plans_blocked"], 0)
        self.assertEqual(len(result["batch_digest_sha256"]), 64)

    def test_malformed_plan_raises_value_error(self) -> None:
        rubric = adapter.load_rubric(FIXTURES / "rubric.json")
        pack = adapter.load_country_pack(FIXTURES / "packs", "gb")
        bad_cases = [
            {"plan_id": "", "country": "gb", "overall_score": 90, "breach_sla_hours": 12},
            {"plan_id": "BAD-1", "country": "gb", "overall_score": -1, "breach_sla_hours": 12},
            {"plan_id": "BAD-2", "country": "gb", "overall_score": 90, "breach_sla_hours": "soon"},
        ]
        for case in bad_cases:
            with self.assertRaises(ValueError):
                adapter.evaluate_plan(case, rubric, pack)

    def test_exact_boundary_score_and_sla(self) -> None:
        rubric = adapter.load_rubric(FIXTURES / "rubric.json")
        pack = adapter.load_country_pack(FIXTURES / "packs", "gb")
        base = {
            "plan_id": "BND",
            "country": "gb",
            "touches_public_site": False,
            "disclosures_present": [],
            "adds_non_essential_tracking": False,
            "has_prior_consent": False,
        }
        ok = adapter.evaluate_plan({**base, "overall_score": 80, "breach_sla_hours": 72}, rubric, pack)
        low = adapter.evaluate_plan({**base, "overall_score": 79.9, "breach_sla_hours": 72}, rubric, pack)
        sla = adapter.evaluate_plan({**base, "overall_score": 80, "breach_sla_hours": 73}, rubric, pack)
        self.assertTrue(ok["approved"])
        self.assertEqual(low["code"], "LOW_AUDIT_SCORE")
        self.assertEqual(sla["code"], "BREACH_SLA_EXCEEDED")

    def test_missing_or_corrupt_pack_raises_clear_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            adapter.load_country_pack(FIXTURES / "packs", "xx")
        with tempfile.TemporaryDirectory() as tmp:
            bad_dir = Path(tmp) / "gb"
            bad_dir.mkdir(parents=True)
            (bad_dir / "rules.json").write_text("{not-json", encoding="utf-8")
            with self.assertRaises(ValueError):
                adapter.load_country_pack(Path(tmp), "gb")

    def test_accounting_invariant_and_digest_order_invariance(self) -> None:
        data = json.loads((FIXTURES / "batch.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            rev_path = Path(tmp) / "rev.json"
            rev_path.write_text(json.dumps({"cases": list(reversed(data["cases"]))}), encoding="utf-8")
            fwd = adapter.evaluate_batch(FIXTURES / "batch.json", FIXTURES / "packs", FIXTURES / "rubric.json")
            rev = adapter.evaluate_batch(rev_path, FIXTURES / "packs", FIXTURES / "rubric.json")
        self.assertEqual(fwd["plans_in"], fwd["plans_approved"] + fwd["plans_blocked"])
        self.assertEqual(fwd["batch_digest_sha256"], rev["batch_digest_sha256"])

    def test_cli_runs_end_to_end_on_fixtures(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(ADAPTER_DIR / "adapter.py"),
                "--packs", str(FIXTURES / "packs"),
                "--rubric", str(FIXTURES / "rubric.json"),
                "--batch", str(FIXTURES / "batch.json"),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["matched"], 10)
        self.assertEqual(payload["baseline_matched"], 2)


if __name__ == "__main__":
    unittest.main()
