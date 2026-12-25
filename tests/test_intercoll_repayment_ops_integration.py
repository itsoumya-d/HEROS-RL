# SPDX-License-Identifier: MIT
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_PATH = ROOT / "integrations" / "intercoll-repayment-ops" / "adapter.py"
FIXTURES_DIR = ROOT / "integrations" / "intercoll-repayment-ops" / "fixtures"
BATCH_PATH = FIXTURES_DIR / "batch.json"
SNAPSHOT_PATH = FIXTURES_DIR / "repayment_snapshot.json"

_SPEC = importlib.util.spec_from_file_location("intercoll_repayment_ops_adapter", ADAPTER_PATH)
assert _SPEC and _SPEC.loader
adapter = importlib.util.module_from_spec(_SPEC)
sys.modules["intercoll_repayment_ops_adapter"] = adapter
_SPEC.loader.exec_module(adapter)


def _start_mock_server(snapshot: dict):
    seen_paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            parsed = urlparse(self.path)
            seen_paths.append(self.path)
            cc = parse_qs(parsed.query).get("country", [""])[0].lower()
            if parsed.path == "/health":
                body = snapshot["health"]
                code = 200
            elif parsed.path == "/api/accounts":
                body = snapshot["accounts"].get(cc)
                code = 200 if body is not None else 400
                if body is None:
                    body = {"error": f"unknown country '{cc}'"}
            elif parsed.path == "/api/freshness":
                body = snapshot["freshness"]["by_country"].get(cc)
                code = 200 if body is not None else 400
                if body is None:
                    body = {"error": f"unknown country '{cc}'"}
            else:
                body = {"error": "not found"}
                code = 404
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}", seen_paths


class IntercollRepaymentOpsIntegrationTests(unittest.TestCase):
    def test_fixture_batch_row_accounting_and_decisions(self):
        report = adapter.run_batch(BATCH_PATH, snapshot_path=SNAPSHOT_PATH)
        self.assertEqual(report["rows_in"], 6)
        self.assertEqual(report["rows_out"], 2)
        self.assertEqual(report["rows_rejected"], 4)
        self.assertEqual(report["rows_in"], report["rows_out"] + report["rows_rejected"])
        by_id = {row["id"]: row for row in report["results"]}
        self.assertEqual(by_id["mig-sg-safe-add"]["decision"], "allow")
        self.assertEqual(by_id["mig-sg-expand-rename"]["decision"], "allow")
        self.assertEqual(by_id["mig-nz-destructive-protected"]["decision"], "reject")
        self.assertIn("protected status", by_id["mig-nz-destructive-protected"]["reason"])
        self.assertEqual(by_id["mig-gb-stale-pack"]["decision"], "reject")
        self.assertIn("stale rule pack", by_id["mig-gb-stale-pack"]["reason"])
        self.assertEqual(by_id["mig-sg-malformed"]["decision"], "reject")
        self.assertIn("malformed", by_id["mig-sg-malformed"]["reason"])
        self.assertEqual(by_id["mig-zz-unknown-country"]["decision"], "reject")

    def test_http_mode_uses_public_endpoints(self):
        snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        server, base_url, seen = _start_mock_server(snapshot)
        try:
            state = adapter.fetch_ledger_state("sg", base_url=base_url)
            self.assertEqual(state["country"], "sg")
            self.assertEqual(len(state["accounts"]), 1)
            self.assertIn("/health", seen)
            self.assertIn("/api/accounts?country=sg", seen)
            self.assertIn("/api/freshness?country=sg", seen)
        finally:
            server.shutdown()
            server.server_close()

    def test_empty_batch_returns_zero_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_path = Path(tmp) / "empty.json"
            empty_path.write_text(json.dumps({"rows": []}), encoding="utf-8")
            report = adapter.run_batch(empty_path, snapshot_path=SNAPSHOT_PATH)
        self.assertEqual(report["rows_in"], 0)
        self.assertEqual(report["rows_out"], 0)
        self.assertEqual(report["rows_rejected"], 0)
        self.assertEqual(report["results"], [])

    def test_malformed_row_is_rejected_without_crashing(self):
        state = adapter.fetch_ledger_state("sg", snapshot_path=SNAPSHOT_PATH)
        non_dict = adapter.evaluate_migration_row("bad-row", state=state)
        self.assertEqual(non_dict["decision"], "reject")
        self.assertIn("malformed row", non_dict["reason"])

    def test_boundary_min_reward_exact_threshold(self):
        batch = json.loads(BATCH_PATH.read_text(encoding="utf-8"))
        row = batch["rows"][0]
        state = adapter.fetch_ledger_state("sg", snapshot_path=SNAPSHOT_PATH)
        allowed = adapter.evaluate_migration_row(row, state=state, min_reward=1.0)
        self.assertEqual(allowed["decision"], "allow")
        self.assertEqual(allowed["reward"], 1.0)
        rejected = adapter.evaluate_migration_row(row, state=state, min_reward=1.001)
        self.assertEqual(rejected["decision"], "reject")

    def test_unreachable_http_endpoint_raises_clear_error(self):
        with self.assertRaises(adapter.RepaymentOpsClientError):
            adapter.fetch_ledger_state("sg", base_url="http://127.0.0.1:9", timeout_s=0.3)

    def test_missing_snapshot_file_raises_clear_error(self):
        with self.assertRaises(adapter.RepaymentOpsClientError):
            adapter.fetch_ledger_state("sg", snapshot_path=FIXTURES_DIR / "does_not_exist.json")

    def test_idempotent_repeated_runs(self):
        first = adapter.run_batch(BATCH_PATH, snapshot_path=SNAPSHOT_PATH)
        second = adapter.run_batch(BATCH_PATH, snapshot_path=SNAPSHOT_PATH)
        self.assertEqual(first["rows_in"], second["rows_in"])
        self.assertEqual(first["rows_out"], second["rows_out"])
        self.assertEqual(first["rows_rejected"], second["rows_rejected"])
        self.assertEqual(first["results"], second["results"])


if __name__ == "__main__":
    unittest.main()
