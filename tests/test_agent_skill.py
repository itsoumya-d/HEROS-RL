"""End-to-end tests for the HEROS-RL agent skill workflow and thin repair gate."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL_MD = ROOT / "skills" / "heros-rl" / "SKILL.md"
FIXTURE_JSONL = ROOT / "skills" / "heros-rl" / "fixtures" / "completions.jsonl"
REPAIR_WRAPPER = ROOT / "scripts" / "run_skill_repair.py"


class TestAgentSkill(unittest.TestCase):
    def test_end_to_end_skill_commands_pass_on_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_scores = Path(tmpdir) / "scores.json"
            proc_ds = subprocess.run(
                [sys.executable, "scripts/build_dataset.py", "--check"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ds.returncode, 0, proc_ds.stderr)

            proc_exp = subprocess.run(
                [sys.executable, "-m", "heros_rl.exploit_regression"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_exp.returncode, 0, proc_exp.stderr)

            proc_score = subprocess.run(
                [
                    sys.executable,
                    "scripts/score_completions.py",
                    "--completions",
                    str(FIXTURE_JSONL),
                    "--output",
                    str(out_scores),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_score.returncode, 0, proc_score.stderr)
            self.assertTrue(out_scores.is_file())
            data = json.loads(out_scores.read_text(encoding="utf-8"))
            self.assertGreater(data["pass@1"], 0.0)

    def test_empty_and_malformed_repair_payloads_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_path = Path(tmpdir) / "empty.json"
            empty_path.write_text("{}", encoding="utf-8")
            proc_empty = subprocess.run(
                [sys.executable, str(REPAIR_WRAPPER), "--input", str(empty_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_empty.returncode, 0)

            bad_path = Path(tmpdir) / "bad.json"
            bad_path.write_text("{not-json", encoding="utf-8")
            proc_bad = subprocess.run(
                [sys.executable, str(REPAIR_WRAPPER), "--input", str(bad_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad.returncode, 0)

    def test_write_gate_stops_for_approval_unless_approved(self) -> None:
        payload = {
            "case_id": "heros-mig-0001",
            "country": "base",
            "format_weight": 0.4,
            "accuracy_weight": 0.6,
            "completion": "```sql\n<think>Expand then contract.</think>\n<answer>\nMIGRATION:\nALTER TABLE t ADD COLUMN c TEXT;\nROLLBACK:\nALTER TABLE t DROP COLUMN IF EXISTS c;\n</answer>\n```",
            "case": {"id": "heros-mig-0001", "hazard": "drop_column", "data_loss": False, "requires_expand_contract": True},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "payload.json"
            out_path = Path(tmpdir) / "repaired.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")

            blocked = subprocess.run(
                [sys.executable, str(REPAIR_WRAPPER), "--input", str(in_path), "--write", str(out_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(blocked.returncode, 2)
            self.assertFalse(out_path.exists())
            self.assertIn("approval", blocked.stderr.lower())

            allowed = subprocess.run(
                [sys.executable, str(REPAIR_WRAPPER), "--input", str(in_path), "--write", str(out_path), "--approve"],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(allowed.returncode, 0, allowed.stderr)
            self.assertTrue(out_path.is_file())
            result = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(result["passed"])

    def test_missing_input_file_returns_clear_error(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPAIR_WRAPPER), "--input", "/nonexistent/skill_case.json"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("not found", proc.stderr.lower())

    def test_skill_markdown_and_readme_sections_present_with_min_five_steps(self) -> None:
        skill_text = SKILL_MD.read_text(encoding="utf-8")
        step_lines = [ln for ln in skill_text.splitlines() if ln.strip().startswith(("1.", "2.", "3.", "4.", "5.", "6."))]
        self.assertGreaterEqual(len(step_lines), 5)
        self.assertIn("scripts/build_dataset.py --check", skill_text)
        self.assertIn("scripts/score_completions.py", skill_text)
        self.assertIn("--approve", skill_text)

        readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("Use it from an agent", readme_text)
        self.assertIn("skills/heros-rl/SKILL.md", readme_text)

    def test_dry_run_property_does_not_create_output_files(self) -> None:
        payload = {
            "case_id": "heros-mig-0001",
            "country": "base",
            "format_weight": 0.4,
            "accuracy_weight": 0.6,
            "completion": "<think>Ok.</think>\n<answer>\nMIGRATION:\nALTER TABLE t ADD COLUMN c TEXT;\nROLLBACK:\nALTER TABLE t DROP COLUMN IF EXISTS c;\n</answer>",
            "case": {"id": "heros-mig-0001", "hazard": "drop_column", "data_loss": False, "requires_expand_contract": True},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "dry.json"
            in_path.write_text(json.dumps(payload), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(REPAIR_WRAPPER), "--input", str(in_path)],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertTrue(parsed["dry_run"])
            self.assertTrue(parsed["passed"])
            self.assertEqual(list(Path(tmpdir).iterdir()), [in_path])


if __name__ == "__main__":
    unittest.main()
