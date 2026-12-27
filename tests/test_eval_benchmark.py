# SPDX-License-Identifier: MIT
import tempfile
import unittest
from pathlib import Path

from eval.benchmark import DEFAULT_DATASET, main, render_readme_table, run_benchmark


class EvalBenchmarkTests(unittest.TestCase):
    def test_benchmark_measures_accuracy_latency_and_throughput(self):
        report = run_benchmark(dataset_path=DEFAULT_DATASET, limit=50)
        self.assertEqual(report["case_count"], 50)
        rows = {row.suite: row for row in report["rows"]}
        self.assertEqual(set(rows), {
            "oracle_expand_contract",
            "naive_direct_ddl",
            "group_consensus_k4",
            "nz_compliance_gate",
        })
        # The reference plans score 1.0 on every family except widen_type, where
        # the static audit treats the (correct) column TYPE change as destructive
        # and gives 0.9: 5 of the 50 cases, so Pass@1 is 0.9.
        self.assertAlmostEqual(rows["oracle_expand_contract"].pass_at_1, 0.9)
        self.assertGreater(rows["oracle_expand_contract"].pass_at_1, rows["naive_direct_ddl"].pass_at_1)
        self.assertEqual(rows["group_consensus_k4"].samples, 200)
        self.assertAlmostEqual(rows["group_consensus_k4"].cons_at_k, 0.9)
        self.assertAlmostEqual(rows["nz_compliance_gate"].pass_at_1, 0.4)
        for row in report["rows"]:
            self.assertGreater(row.throughput_cps, 0.0)
            self.assertGreaterEqual(row.p95_ms, row.p50_ms)

    def test_naive_completions_never_pass(self):
        # Naive answers either run the destructive DDL directly or, on safe
        # families, add an unrelated column with a comment-only rollback.
        report = run_benchmark(dataset_path=DEFAULT_DATASET, limit=50)
        rows = {row.suite: row for row in report["rows"]}
        self.assertEqual(rows["naive_direct_ddl"].pass_at_1, 0.0)

    def test_readme_table_has_exactly_five_lines(self):
        report = run_benchmark(dataset_path=DEFAULT_DATASET, limit=20)
        table = render_readme_table(report["rows"])
        self.assertEqual(len(table.splitlines()), 5)

    def test_cli_writes_markdown_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "report.md"
            rc = main(["--limit", "20", "--output", str(out)])
            self.assertEqual(rc, 0)
            text = out.read_text(encoding="utf-8")
            self.assertIn("HEROS-RL Deterministic Benchmark", text)
            self.assertIn("oracle_expand_contract", text)
            self.assertIn("nz_compliance_gate", text)


if __name__ == "__main__":
    unittest.main()
