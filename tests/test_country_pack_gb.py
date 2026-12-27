# SPDX-License-Identifier: MIT
import unittest

from heros_rl import (
    RewardFunction,
    UnknownCountryPackError,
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

# A row purge changes no schema, so this case carries the purged table
# with identical old/target schema (the reward's grounding gate is skipped).
PURGE_CASE = {
    "requires_expand_contract": False,
    "data_loss": True,
    "old_schema": "TABLE accounting_entries\nCOLUMN id bigint NOT_NULL",
    "target_schema": "TABLE accounting_entries\nCOLUMN id bigint NOT_NULL",
}
EXPAND_CASE = {
    "old_schema": "TABLE users\nCOLUMN full_name text NULLABLE",
    "target_schema": "TABLE users\nCOLUMN display_name text NULLABLE",
    "requires_expand_contract": True,
    "data_loss": False,
}

GOOD_SAFE = """<think>Nullable column add.</think>
<answer>
MIGRATION:
ALTER TABLE users ADD COLUMN bio text;
ROLLBACK:
ALTER TABLE users DROP COLUMN bio;
</answer>"""

GOOD_EXPAND = """<think>Expand then backfill.</think>
<answer>
MIGRATION:
ALTER TABLE users ADD COLUMN display_name text;
UPDATE users SET display_name = full_name;
ROLLBACK:
ALTER TABLE users DROP COLUMN display_name;
</answer>"""

GOOD_TAX_PURGE = """<think>Archive and purge expired company accounting records.</think>
<answer>
MIGRATION:
CREATE TABLE ledger_archive AS SELECT * FROM accounting_entries;
DELETE FROM accounting_entries WHERE fy_year < 2019;
ROLLBACK:
INSERT INTO accounting_entries SELECT * FROM ledger_archive;
</answer>"""

HMRC_URL = "https://www.gov.uk/running-a-limited-company/company-and-accounting-records"
ICO_BREACH_URL = "https://ico.org.uk/for-organisations/report-a-breach/personal-data-breach/"
ICO_STORAGE_URL = (
    "https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/"
    "data-protection-principles/a-guide-to-the-data-protection-principles/"
    "storage-limitation/"
)
ICO_TRANSFER_URL = (
    "https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/"
    "international-transfers/a-brief-guide-to-international-transfers/"
)


class UnitedKingdomCountryPackTests(unittest.TestCase):
    def test_unknown_country_raises_and_default_base_preserved(self):
        with self.assertRaises(UnknownCountryPackError):
            load_pack("xx")
        with self.assertRaises(UnknownCountryPackError):
            RewardFunction(country="invalid")
        default_rf = RewardFunction()
        self.assertEqual(default_rf.country, "base")

    def test_gb_registered_and_default_expand_accuracy_unchanged(self):
        self.assertIn("gb", list_countries())
        m, r = extract_sections(GOOD_EXPAND)
        self.assertAlmostEqual(static_accuracy(m, r, EXPAND_CASE, country="base"), 1.0)

    def test_gb_hmrc_company_records_6y_retention_boundary(self):
        """Worked example from https://www.gov.uk/running-a-limited-company/company-and-accounting-records"""
        rf = RewardFunction(country="gb")
        rule = load_pack("gb").rule_by_id("gb-hmrc-company-records-6y")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], HMRC_URL)
        self.assertEqual(rule["values"]["min_retention_tax_years"], 6)

        too_short = {**PURGE_CASE, "gb_compliance": {"data_class": "tax_record", "retention_years": 5}}
        bad = rf(GOOD_TAX_PURGE, too_short)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn("6", bad.error or "")

        exact_6y = {**PURGE_CASE, "gb_compliance": {"data_class": "tax_record", "retention_years": 6}}
        ok = rf(GOOD_TAX_PURGE, exact_6y)
        self.assertGreater(ok.accuracy, 0.0)
        self.assertIsNone(ok.error)

    def test_gb_hmrc_companies_house_off_site_notice(self):
        """Worked example from https://www.gov.uk/running-a-limited-company/company-and-accounting-records"""
        rf = RewardFunction(country="gb")
        unnotified = {
            **SAFE_CASE,
            "gb_compliance": {
                "data_class": "tax_record",
                "retention_years": 6,
                "kept_away_from_registered_office": True,
                "companies_house_notified": False,
            },
        }
        bad = rf(GOOD_SAFE, unnotified)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn("Companies House", bad.error or "")

        notified = {
            **SAFE_CASE,
            "gb_compliance": {
                "data_class": "tax_record",
                "retention_years": 6,
                "kept_away_from_registered_office": True,
                "companies_house_notified": True,
            },
        }
        ok = rf(GOOD_SAFE, notified)
        self.assertAlmostEqual(ok.accuracy, 1.0)

    def test_gb_ukgdpr_breach_72_hours_window(self):
        """Worked example from https://ico.org.uk/for-organisations/report-a-breach/personal-data-breach/"""
        rf = RewardFunction(country="gb")
        rule = load_pack("gb").rule_by_id("gb-ukgdpr-breach-notification-72h")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], ICO_BREACH_URL)
        self.assertEqual(rule["values"]["max_breach_notify_hours"], 72)

        late = {**SAFE_CASE, "gb_compliance": {"data_class": "personal_info", "breach_notify_hours": 73}}
        bad = rf(GOOD_SAFE, late)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn("72", bad.error or "")

        on_time = {**SAFE_CASE, "gb_compliance": {"data_class": "personal_info", "breach_notify_hours": 72}}
        ok = rf(GOOD_SAFE, on_time)
        self.assertAlmostEqual(ok.accuracy, 1.0)

    def test_gb_ukgdpr_storage_limitation_blocks_over_retention(self):
        """Worked example from https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/data-protection-principles/a-guide-to-the-data-protection-principles/storage-limitation/"""
        rf = RewardFunction(country="gb")
        rule = load_pack("gb").rule_by_id("gb-ukgdpr-storage-limitation")
        self.assertEqual(rule["source_url"], ICO_STORAGE_URL)

        over_retained = {
            **SAFE_CASE,
            "gb_compliance": {"data_class": "personal_info", "retention_exceeds_purpose": True},
        }
        bad = rf(GOOD_SAFE, over_retained)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn("Storage limitation", bad.error or "")

        research_safeguarded = {
            **SAFE_CASE,
            "gb_compliance": {
                "data_class": "personal_info",
                "retention_exceeds_purpose": True,
                "archiving_or_research_safeguarded": True,
            },
        }
        ok = rf(GOOD_SAFE, research_safeguarded)
        self.assertAlmostEqual(ok.accuracy, 1.0)

    def test_gb_ukgdpr_international_transfers_requires_mechanism(self):
        """Worked example from https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/international-transfers/a-brief-guide-to-international-transfers/"""
        rf = RewardFunction(country="gb")
        rule = load_pack("gb").rule_by_id("gb-ukgdpr-international-transfers")
        self.assertEqual(rule["source_url"], ICO_TRANSFER_URL)

        blocked = rf(
            GOOD_SAFE,
            {
                **SAFE_CASE,
                "gb_compliance": {
                    "data_class": "personal_info",
                    "restricted_transfer": True,
                    "transfer_mechanism": "",
                },
            },
        )
        self.assertEqual(blocked.accuracy, 0.0)
        self.assertIn("restricted transfer", (blocked.error or "").lower())

        allowed = rf(
            GOOD_SAFE,
            {
                **SAFE_CASE,
                "gb_compliance": {
                    "data_class": "personal_info",
                    "restricted_transfer": True,
                    "transfer_mechanism": "idta",
                },
            },
        )
        self.assertAlmostEqual(allowed.accuracy, 1.0)

    def test_gb_malformed_payload_and_bool_rejected(self):
        rf = RewardFunction(country="gb")
        bad_payload = rf(GOOD_SAFE, {**SAFE_CASE, "gb_compliance": "not-a-dict"})
        self.assertEqual(bad_payload.accuracy, 0.0)
        self.assertIn("malformed", (bad_payload.error or "").lower())

        unknown_class = rf(GOOD_SAFE, {**SAFE_CASE, "gb_compliance": {"data_class": "secret"}})
        self.assertEqual(unknown_class.accuracy, 0.0)
        self.assertIn("malformed", (unknown_class.error or "").lower())

        bool_hours = rf(GOOD_SAFE, {**SAFE_CASE, "gb_compliance": {"data_class": "personal_info", "breach_notify_hours": True}})
        self.assertEqual(bool_hours.accuracy, 0.0)
        self.assertIn("malformed", (bool_hours.error or "").lower())


if __name__ == "__main__":
    unittest.main()
