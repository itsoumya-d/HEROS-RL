import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from heros_rl import RewardFunction, check_pack_freshness

GB_TAX_URL = "https://www.gov.uk/running-a-limited-company/company-and-accounting-records"


def _write_lock(root: Path, url: str = GB_TAX_URL) -> None:
    (root / "sources.lock.json").write_text(
        json.dumps(
            {
                "checked_on": "2026-12-08",
                "sources": [
                    {
                        "id": "gb-hmrc-company-records",
                        "authority": "HM Revenue & Customs / GOV.UK (UK)",
                        "source_url": url,
                        "checked_on": "2026-12-05",
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


class DailyWatchTests(unittest.TestCase):
    def test_watch_unchanged_fixture_writes_nothing(self) -> None:
        from scripts.watch import hash_text, run_watch, strip_html

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_lock(root)
            html_body = "<html><body><h1>Records</h1><p>Keep records for 6 years.</p></body></html>"
            page = root / "page.html"
            page.write_text(html_body, encoding="utf-8")

            norm = strip_html(html_body)
            watch_dir = root / "watch"
            watch_dir.mkdir(parents=True)
            latest_payload = {
                "checked_at": "2026-12-07T06:00:00+00:00",
                "timezone": "UTC",
                "sources": {
                    GB_TAX_URL: {
                        "id": "gb-hmrc-company-records",
                        "country": "gb",
                        "authority": "HM Revenue & Customs / GOV.UK (UK)",
                        "hash": hash_text(norm),
                        "changed_at": None,
                        "text_lines": norm.splitlines(),
                        "error": None,
                    }
                },
            }
            latest_file = watch_dir / "latest.json"
            original_latest = json.dumps(latest_payload, indent=2)
            latest_file.write_text(original_latest, encoding="utf-8")

            result = run_watch(
                base_dir=root,
                today="2026-12-08",
                tz_name="Europe/London",
                fixture_map={GB_TAX_URL: str(page)},
            )
            self.assertFalse(result["changed"])
            self.assertEqual(result["errors"], [])
            dated = list((watch_dir / "gb").glob("*.json")) if (watch_dir / "gb").exists() else []
            self.assertEqual(dated, [])
            self.assertEqual(latest_file.read_text(encoding="utf-8"), original_latest)

    def test_watch_changed_fixture_writes_dated_diff(self) -> None:
        from scripts.watch import hash_text, run_watch, strip_html

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_lock(root)
            old_html = "<html><body><h1>Records</h1><p>Keep records for 6 years.</p></body></html>"
            new_html = "<html><body><h1>Records</h1><p>Keep records for 7 years.</p></body></html>"
            page = root / "page.html"
            page.write_text(new_html, encoding="utf-8")

            old_norm = strip_html(old_html)
            watch_dir = root / "watch"
            watch_dir.mkdir(parents=True)
            (watch_dir / "latest.json").write_text(
                json.dumps(
                    {
                        "checked_at": "2026-12-07T06:00:00+00:00",
                        "timezone": "UTC",
                        "sources": {
                            GB_TAX_URL: {
                                "id": "gb-hmrc-company-records",
                                "country": "gb",
                                "authority": "HM Revenue & Customs / GOV.UK (UK)",
                                "hash": hash_text(old_norm),
                                "changed_at": None,
                                "text_lines": old_norm.splitlines(),
                                "error": None,
                            }
                        },
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

            result = run_watch(
                base_dir=root,
                today="2026-12-08",
                tz_name="UTC",
                fixture_map={GB_TAX_URL: str(page)},
            )
            self.assertTrue(result["changed"])
            self.assertEqual(result["errors"], [])
            dated = list((watch_dir / "gb").glob("*.json"))
            self.assertEqual(len(dated), 1)
            self.assertEqual(dated[0].name, "2026-12-08.json")
            report = json.loads(dated[0].read_text(encoding="utf-8"))
            self.assertEqual(len(report["changes"]), 1)
            diff_text = "\n".join(report["changes"][0]["changed_lines"])
            self.assertIn("7 years", diff_text)

    def test_watch_unreachable_source_caught_and_exits_zero(self) -> None:
        import urllib.error
        from scripts.watch import run_watch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_lock(root)
            with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("timed out")):
                result = run_watch(base_dir=root, today="2026-12-08", tz_name="UTC")
            self.assertEqual(len(result["errors"]), 1)
            self.assertIn("FAILED", result["errors"][0])
            self.assertIn(GB_TAX_URL, result["errors"][0])

    def test_runtime_reward_warns_when_source_newer_than_pack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            watch_path = Path(tmp) / "latest.json"
            watch_path.write_text(
                json.dumps(
                    {
                        "checked_at": "2026-12-08T06:00:00+00:00",
                        "sources": {
                            GB_TAX_URL: {
                                "id": "gb-hmrc-company-records",
                                "country": "gb",
                                "hash": "abc",
                                "changed_at": "2026-12-08T06:00:00+00:00",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertWarns(UserWarning):
                rf = RewardFunction(country="gb", timezone="UTC", watch_path=watch_path)
            self.assertEqual(len(rf.stale_source_warnings), 1)
            self.assertIn("gb-hmrc-company-records", rf.stale_source_warnings[0])

    def test_timezone_boundary_and_invalid_tz_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            watch_path = Path(tmp) / "latest.json"
            # UTC 2026-12-06T03:00:00+00:00 == 2026-12-05T19:00:00-08:00 in America/Los_Angeles
            watch_path.write_text(
                json.dumps(
                    {
                        "sources": {
                            "src-1": {
                                "id": "gb-hmrc-company-records",
                                "country": "gb",
                                "changed_at": "2026-12-06T03:00:00+00:00",
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            stale_utc = check_pack_freshness("gb", checked_on="2026-12-05", tz_name="UTC", watch_path=watch_path)
            fresh_la = check_pack_freshness(
                "gb", checked_on="2026-12-05", tz_name="America/Los_Angeles", watch_path=watch_path
            )
            self.assertEqual(len(stale_utc), 1)
            self.assertEqual(fresh_la, [])

            with self.assertRaises(ValueError):
                check_pack_freshness("gb", checked_on="2026-12-05", tz_name="Mars/Olympus", watch_path=watch_path)

    def test_watch_cli_subprocess_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_lock(root)
            page = root / "p.html"
            page.write_text("<html><body><p>Initial version</p></body></html>", encoding="utf-8")
            fmap = root / "fixtures.json"
            fmap.write_text(json.dumps({GB_TAX_URL: str(page)}), encoding="utf-8")

            repo_root = Path(__file__).resolve().parent.parent
            proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "scripts" / "watch.py"),
                    "--base-dir",
                    str(root),
                    "--today",
                    "2026-12-08",
                    "--fixture-map",
                    str(fmap),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("WATCH SUMMARY", proc.stdout)
