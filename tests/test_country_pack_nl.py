# SPDX-License-Identifier: MIT
import json
import tempfile
import unittest
import warnings
from pathlib import Path

from heros_rl import (
    RewardFunction,
    UnknownCountryPackError,
    check_pack_freshness,
    list_countries,
    load_pack,
)
from heros_rl.rewards import extract_sections, static_accuracy

SAFE_CASE = {
    "old_schema": "TABLE users\nCOLUMN id bigint NOT_NULL",
    "target_schema": "TABLE users\nCOLUMN id bigint NOT_NULL\nCOLUMN bio text NULLABLE",
    "requires_expand_contract": False,
    "data_loss": False,
}

EXPAND_CASE = {
    "old_schema": "TABLE users\nCOLUMN full_name text NULLABLE",
    "target_schema": "TABLE users\nCOLUMN display_name text NULLABLE",
    "requires_expand_contract": True,
    "data_loss": False,
}

GOOD_EXPAND = """<think>Expand then backfill.</think>
<answer>
MIGRATION:
ALTER TABLE users ADD COLUMN display_name text;
UPDATE users SET display_name = full_name;
ROLLBACK:
ALTER TABLE users DROP COLUMN display_name;
</answer>"""

GOOD_TAX_PURGE = """<think>Archive and purge expired accounting records.</think>
<answer>
MIGRATION:
CREATE TABLE ledger_archive AS SELECT * FROM accounting_entries;
DELETE FROM accounting_entries WHERE fiscal_year < 2018;
ROLLBACK:
INSERT INTO accounting_entries SELECT * FROM ledger_archive;
</answer>"""

RVO_RECORDS_URL = "https://business.gov.nl/regulations/keeping-business-records/"
RVO_PRIVACY_URL = "https://business.gov.nl/regulations/protection-personal-data/"
RVO_REGISTER_URL = "https://business.gov.nl/regulations/drawing-up-a-processing-register/"
RVO_DPIA_URL = "https://business.gov.nl/regulations/data-protection-impact-assesment-dpia/"


class NetherlandsCountryPackTests(unittest.TestCase):
    def test_unknown_country_raises_and_default_base_preserved(self) -> None:
        with self.assertRaises(UnknownCountryPackError):
            load_pack("xx")
        with self.assertRaises(UnknownCountryPackError):
            RewardFunction(country="invalid")
        self.assertEqual(RewardFunction().country, "base")

    def test_nl_registered_and_expand_accuracy_unchanged(self) -> None:
        self.assertIn("nl", list_countries())
        m, r = extract_sections(GOOD_EXPAND)
        self.assertAlmostEqual(static_accuracy(m, r, EXPAND_CASE, country="nl"), 1.0)
        self.assertAlmostEqual(static_accuracy(m, r, EXPAND_CASE, country="base"), 1.0)

    def test_nl_business_records_7y_and_10y_retention(self) -> None:
        """Worked examples from https://business.gov.nl/regulations/keeping-business-records/"""
        rf = RewardFunction(country="nl")
        rule = load_pack("nl").rule_by_id("nl-rvo-business-records-retention")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], RVO_RECORDS_URL)

        short_general = {
            **SAFE_CASE,
            "nl_compliance": {"data_class": "tax_record", "record_category": "general", "retention_years": 6},
        }
        bad = rf(GOOD_TAX_PURGE, short_general)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn(RVO_RECORDS_URL, bad.error or "")

        ok_general = {
            **SAFE_CASE,
            "nl_compliance": {"data_class": "tax_record", "record_category": "general", "retention_years": 7},
        }
        self.assertIsNone(rf(GOOD_TAX_PURGE, ok_general).error)

        for cat in ("immovable_property", "oss_union_scheme"):
            too_short = {
                **SAFE_CASE,
                "nl_compliance": {"data_class": "tax_record", "record_category": cat, "retention_years": 9},
            }
            self.assertEqual(rf(GOOD_TAX_PURGE, too_short).accuracy, 0.0)
            ok_10y = {
                **SAFE_CASE,
                "nl_compliance": {"data_class": "tax_record", "record_category": cat, "retention_years": 10},
            }
            self.assertIsNone(rf(GOOD_TAX_PURGE, ok_10y).error)

        print_only = {
            **SAFE_CASE,
            "nl_compliance": {"data_class": "tax_record", "retention_years": 7, "only_printed_copy": True},
        }
        self.assertEqual(rf(GOOD_TAX_PURGE, print_only).accuracy, 0.0)

        inaccessible = {
            **SAFE_CASE,
            "nl_compliance": {"data_class": "tax_record", "retention_years": 7, "digital_files_accessible": False},
        }
        self.assertEqual(rf(GOOD_TAX_PURGE, inaccessible).accuracy, 0.0)

    def test_nl_avg_breach_72h_and_internal_register(self) -> None:
        """Worked example from https://business.gov.nl/regulations/protection-personal-data/"""
        rf = RewardFunction(country="nl")
        rule = load_pack("nl").rule_by_id("nl-avg-breach-72h-and-register")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], RVO_PRIVACY_URL)

        late = {**EXPAND_CASE, "nl_compliance": {"data_class": "personal_info", "breach_notify_hours": 73}}
        bad = rf(GOOD_EXPAND, late)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn(RVO_PRIVACY_URL, bad.error or "")

        unfiled = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "breach_notify_hours": 72,
                "breach_registered_internally": False,
            },
        }
        self.assertEqual(rf(GOOD_EXPAND, unfiled).accuracy, 0.0)

        ok = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "breach_notify_hours": 72,
                "breach_registered_internally": True,
            },
        }
        self.assertIsNone(rf(GOOD_EXPAND, ok).error)

    def test_nl_avg_retention_and_non_eea_transfer(self) -> None:
        """Worked example from https://business.gov.nl/regulations/protection-personal-data/"""
        rf = RewardFunction(country="nl")
        stale = {
            **EXPAND_CASE,
            "nl_compliance": {"data_class": "personal_info", "retention_exceeds_purpose": True},
        }
        self.assertEqual(rf(GOOD_EXPAND, stale).accuracy, 0.0)

        eea_ok = {
            **EXPAND_CASE,
            "nl_compliance": {"data_class": "personal_info", "transfer_region": "eea"},
        }
        self.assertIsNone(rf(GOOD_EXPAND, eea_ok).error)

        non_eea_bad = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "transfer_region": "non_eea",
                "adequacy_or_safeguard": False,
            },
        }
        self.assertEqual(rf(GOOD_EXPAND, non_eea_bad).accuracy, 0.0)

        non_eea_ok = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "transfer_region": "non_eea",
                "adequacy_or_safeguard": True,
            },
        }
        self.assertIsNone(rf(GOOD_EXPAND, non_eea_ok).error)

    def test_nl_processing_register_staff_and_exceptions(self) -> None:
        """Worked example from https://business.gov.nl/regulations/drawing-up-a-processing-register/"""
        rf = RewardFunction(country="nl")
        rule = load_pack("nl").rule_by_id("nl-avg-processing-register")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], RVO_REGISTER_URL)

        small_occasional = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "staff_count": 250,
                "regular_processing": False,
                "high_risk_processing": False,
                "special_or_criminal_data": False,
                "processing_register_kept": False,
            },
        }
        self.assertIsNone(rf(GOOD_EXPAND, small_occasional).error)

        over_250_missing = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "staff_count": 251,
                "processing_register_kept": False,
            },
        }
        bad = rf(GOOD_EXPAND, over_250_missing)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn(RVO_REGISTER_URL, bad.error or "")

        regular_missing = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "staff_count": 40,
                "regular_processing": True,
                "processing_register_kept": False,
            },
        }
        self.assertEqual(rf(GOOD_EXPAND, regular_missing).accuracy, 0.0)

        special_ok = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "staff_count": 40,
                "special_or_criminal_data": True,
                "processing_register_kept": True,
            },
        }
        self.assertIsNone(rf(GOOD_EXPAND, special_ok).error)

    def test_nl_dpia_two_criteria_and_ap_consultation(self) -> None:
        """Worked example from https://business.gov.nl/regulations/data-protection-impact-assesment-dpia/"""
        rf = RewardFunction(country="nl")
        rule = load_pack("nl").rule_by_id("nl-avg-dpia-two-criteria")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], RVO_DPIA_URL)

        one_criterion = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "dpia_criteria_count": 1,
                "dpia_completed": False,
            },
        }
        self.assertIsNone(rf(GOOD_EXPAND, one_criterion).error)

        two_missing_dpia = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "dpia_criteria_count": 2,
                "dpia_completed": False,
            },
        }
        bad = rf(GOOD_EXPAND, two_missing_dpia)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn(RVO_DPIA_URL, bad.error or "")

        unmitigated_no_ap = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "dpia_criteria_count": 2,
                "dpia_completed": True,
                "unmitigated_high_risk": True,
                "ap_consulted": False,
            },
        }
        self.assertEqual(rf(GOOD_EXPAND, unmitigated_no_ap).accuracy, 0.0)

        unmitigated_with_ap = {
            **EXPAND_CASE,
            "nl_compliance": {
                "data_class": "personal_info",
                "dpia_criteria_count": 2,
                "dpia_completed": True,
                "unmitigated_high_risk": True,
                "ap_consulted": True,
            },
        }
        self.assertIsNone(rf(GOOD_EXPAND, unmitigated_with_ap).error)

    def test_nl_malformed_payload_fails_loudly(self) -> None:
        rf = RewardFunction(country="nl")
        for bad_meta in (
            "invalid",
            {"data_class": "unknown_class"},
            {"data_class": "tax_record", "retention_years": True},
            {"data_class": "personal_info", "breach_notify_hours": True},
            {"data_class": "personal_info", "staff_count": True},
            {"data_class": "personal_info", "dpia_criteria_count": True},
        ):
            res = rf(GOOD_EXPAND, {**SAFE_CASE, "nl_compliance": bad_meta})
            self.assertEqual(res.accuracy, 0.0)
            self.assertIn("Malformed", res.error or "")

    def test_nl_freshness_watch_warning_on_stale_checked_on(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            watch_path = Path(tmp) / "latest.json"
            watch_path.write_text(
                json.dumps(
                    {
                        "checked_at": "2026-12-13T06:00:00+00:00",
                        "sources": {
                            RVO_RECORDS_URL: {
                                "id": "nl-rvo-keeping-business-records",
                                "country": "nl",
                                "hash": "abc",
                                "changed_at": "2026-12-13T06:00:00+00:00",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                stale = check_pack_freshness(
                    "nl", "2026-12-12", tz_name="Europe/Amsterdam", watch_path=watch_path
                )
            self.assertEqual(len(stale), 1)
            self.assertEqual(len(caught), 1)
