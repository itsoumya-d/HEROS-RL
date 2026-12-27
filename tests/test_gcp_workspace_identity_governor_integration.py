# SPDX-License-Identifier: MIT
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_PATH = ROOT / "integrations" / "gcp-workspace-identity-governor" / "adapter.py"
FIXTURES_DIR = ROOT / "integrations" / "gcp-workspace-identity-governor" / "fixtures"
BATCH_PATH = FIXTURES_DIR / "batch.json"
SNAPSHOT_PATH = FIXTURES_DIR / "governor_snapshot.json"

_SPEC = importlib.util.spec_from_file_location("gcp_identity_governor_adapter", ADAPTER_PATH)
assert _SPEC and _SPEC.loader
adapter = importlib.util.module_from_spec(_SPEC)
sys.modules["gcp_identity_governor_adapter"] = adapter
_SPEC.loader.exec_module(adapter)


def _create_stub_governor_repo(root: Path) -> Path:
    gov_dir = root / "src" / "governor"
    gov_dir.mkdir(parents=True)
    (gov_dir / "__init__.py").write_text("", encoding="utf-8")
    (gov_dir / "service_auth_api.py").write_text(
        "print('service_auth_eval before=5/12 after=12/12 refusals=7/7 grants=5/5')\n",
        encoding="utf-8",
    )
    (gov_dir / "mcp_gateway_policy.py").write_text(
        "import json\nprint(json.dumps({'total': 12, 'allowed': 5, 'denied': 7, 'governed_matched': 12}))\n",
        encoding="utf-8",
    )
    pack_dir = root / "packs" / "gb"
    pack_dir.mkdir(parents=True)
    (pack_dir / "rules.json").write_text(
        json.dumps([
            {
                "id": "GB-ICO-UKGDPR-BREACH-72H",
                "domain": "logging",
                "what_it_decides": "Report notifiable personal data breaches within 72 hours.",
                "values": {"incident_reporting_window_hours": 72},
                "source_url": "https://ico.org.uk/for-organisations/report-a-breach/personal-data-breach/personal-data-breaches-a-guide/",
                "checked_on": "2026-12-13",
            }
        ]),
        encoding="utf-8",
    )
    fix_dir = root / "fixtures"
    fix_dir.mkdir(parents=True)
    (fix_dir / "principals.json").write_text(
        json.dumps({
            "migrator-svc@prod.internal": {
                "roles": ["roles/viewer"],
                "scopes": ["db:migrate", "mcp:read"],
            }
        }),
        encoding="utf-8",
    )
    return root


class GcpWorkspaceIdentityGovernorIntegrationTests(unittest.TestCase):
    def test_fixture_batch_row_accounting_and_decisions(self):
        report = adapter.run_batch(BATCH_PATH, snapshot_path=SNAPSHOT_PATH)
        self.assertEqual(report["rows_in"], 6)
        self.assertEqual(report["rows_out"], 2)
        self.assertEqual(report["rows_rejected"], 4)
        self.assertEqual(report["rows_in"], report["rows_out"] + report["rows_rejected"])
        by_id = {row["id"]: row for row in report["results"]}
        self.assertEqual(by_id["mig-gb-safe-least-priv"]["decision"], "allow")
        self.assertEqual(by_id["mig-gb-expand-contract"]["decision"], "allow")
        self.assertEqual(by_id["mig-gb-overprivileged-owner"]["decision"], "reject")
        self.assertIn("overprivileged role", by_id["mig-gb-overprivileged-owner"]["reason"])
        self.assertEqual(by_id["mig-gb-destructive-no-breakglass"]["decision"], "reject")
        self.assertIn("break-glass", by_id["mig-gb-destructive-no-breakglass"]["reason"])
        self.assertEqual(by_id["mig-gb-breach-window-exceeded"]["decision"], "reject")
        self.assertIn("72h", by_id["mig-gb-breach-window-exceeded"]["reason"])
        self.assertEqual(by_id["mig-zz-unknown-country"]["decision"], "reject")

    def test_subprocess_governor_repo_mode_calls_public_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = _create_stub_governor_repo(Path(tmp))
            state = adapter.load_governor_state("gb", governor_repo=repo)
            self.assertEqual(state["country"], "gb")
            self.assertTrue(state["auth_gate"]["ok"])
            self.assertIn("after=12/12", state["auth_gate"]["summary"])
            self.assertTrue(state["gateway_gate"]["ok"])
            self.assertEqual(state["country_rule"]["incident_reporting_window_hours"], 72)

    def test_empty_batch_returns_zero_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_path = Path(tmp) / "empty.json"
            empty_path.write_text(json.dumps({"rows": []}), encoding="utf-8")
            report = adapter.run_batch(empty_path, snapshot_path=SNAPSHOT_PATH)
        self.assertEqual(report["rows_in"], 0)
        self.assertEqual(report["rows_out"], 0)
        self.assertEqual(report["rows_rejected"], 0)
        self.assertEqual(report["results"], [])

    def test_malformed_row_rejected_without_crashing(self):
        state = adapter.load_governor_state("gb", snapshot_path=SNAPSHOT_PATH)
        bad = adapter.evaluate_governed_migration("not-a-dict", state=state)
        self.assertEqual(bad["decision"], "reject")
        self.assertIn("malformed row", bad["reason"])

    def test_boundary_min_reward_and_72h_ico_window(self):
        # Official source: https://ico.org.uk/for-organisations/report-a-breach/personal-data-breach/personal-data-breaches-a-guide/
        batch = json.loads(BATCH_PATH.read_text(encoding="utf-8"))
        row = dict(batch["rows"][0])
        state = adapter.load_governor_state("gb", snapshot_path=SNAPSHOT_PATH)
        row["reporting_hours"] = 72
        self.assertEqual(adapter.evaluate_governed_migration(row, state=state, min_reward=1.0)["decision"], "allow")
        self.assertEqual(adapter.evaluate_governed_migration(row, state=state, min_reward=1.001)["decision"], "reject")
        row["reporting_hours"] = 73
        over = adapter.evaluate_governed_migration(row, state=state, min_reward=0.8)
        self.assertEqual(over["decision"], "reject")
        self.assertIn("GB-ICO-UKGDPR-BREACH-72H", over["reason"])

    def test_unauthenticated_or_missing_mtls_rejected(self):
        batch = json.loads(BATCH_PATH.read_text(encoding="utf-8"))
        state = adapter.load_governor_state("gb", snapshot_path=SNAPSHOT_PATH)
        unauth = dict(batch["rows"][0], auth_allowed=False)
        self.assertIn("unauthenticated", adapter.evaluate_governed_migration(unauth, state=state)["reason"])
        destructive = dict(batch["rows"][3], mtls_verified=False, break_glass_verified=True)
        self.assertIn("mTLS", adapter.evaluate_governed_migration(destructive, state=state)["reason"])

    def test_missing_snapshot_or_bad_repo_raises_clear_error(self):
        with self.assertRaises(adapter.IdentityGovernorClientError):
            adapter.load_governor_state("gb", snapshot_path=FIXTURES_DIR / "missing.json")
        with self.assertRaises(adapter.IdentityGovernorClientError):
            adapter.load_governor_state("gb", governor_repo=FIXTURES_DIR / "missing-repo")

    def test_idempotent_repeated_runs(self):
        first = adapter.run_batch(BATCH_PATH, snapshot_path=SNAPSHOT_PATH)
        second = adapter.run_batch(BATCH_PATH, snapshot_path=SNAPSHOT_PATH)
        self.assertEqual(first["rows_in"], second["rows_in"])
        self.assertEqual(first["rows_out"], second["rows_out"])
        self.assertEqual(first["rows_rejected"], second["rows_rejected"])
        self.assertEqual(first["results"], second["results"])


if __name__ == "__main__":
    unittest.main()
