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
DELETE FROM accounting_entries WHERE fiscal_year < 2016;
ROLLBACK:
INSERT INTO accounting_entries SELECT * FROM ledger_archive;
</answer>"""

AO_147_URL = "https://www.gesetze-im-internet.de/ao_1977/__147.html"
AO_146_URL = "https://www.gesetze-im-internet.de/ao_1977/__146.html"
GDPR_URL = "https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679#d1e3438-1-1"
BDSG_38_URL = "https://www.gesetze-im-internet.de/englisch_bdsg/englisch_bdsg.html#p0277"


class GermanyCountryPackTests(unittest.TestCase):
    def test_unknown_country_raises_and_default_base_preserved(self):
        with self.assertRaises(UnknownCountryPackError):
            load_pack("xx")
        with self.assertRaises(UnknownCountryPackError):
            RewardFunction(country="invalid")
        self.assertEqual(RewardFunction().country, "base")

    def test_de_ao_147_retention_10_8_6_year_boundaries(self):
        """Worked example from https://www.gesetze-im-internet.de/ao_1977/__147.html"""
        self.assertIn("de", list_countries())
        rf = RewardFunction(country="de")
        rule = load_pack("de").rule_by_id("de-ao-147-retention")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], AO_147_URL)

        # Books & annual statements require 10 years
        bad_books = {**SAFE_CASE, "de_compliance": {"data_class": "tax_record", "record_category": "books_statements", "retention_years": 9}}
        self.assertEqual(rf(GOOD_TAX_PURGE, bad_books).accuracy, 0.0)
        ok_books = {**SAFE_CASE, "de_compliance": {"data_class": "tax_record", "record_category": "books_statements", "retention_years": 10}}
        self.assertIsNone(rf(GOOD_TAX_PURGE, ok_books).error)

        # Accounting vouchers (Buchungsbelege) require 8 years
        bad_vouch = {**SAFE_CASE, "de_compliance": {"data_class": "tax_record", "record_category": "booking_vouchers", "retention_years": 7}}
        self.assertEqual(rf(GOOD_TAX_PURGE, bad_vouch).accuracy, 0.0)
        ok_vouch = {**SAFE_CASE, "de_compliance": {"data_class": "tax_record", "record_category": "booking_vouchers", "retention_years": 8}}
        self.assertIsNone(rf(GOOD_TAX_PURGE, ok_vouch).error)

        # Other tax records require 6 years
        bad_other = {**SAFE_CASE, "de_compliance": {"data_class": "tax_record", "record_category": "other_tax", "retention_years": 5}}
        self.assertEqual(rf(GOOD_TAX_PURGE, bad_other).accuracy, 0.0)
        ok_other = {**SAFE_CASE, "de_compliance": {"data_class": "tax_record", "record_category": "other_tax", "retention_years": 6}}
        self.assertIsNone(rf(GOOD_TAX_PURGE, ok_other).error)

    def test_de_ao_146_eu_vs_third_country_storage(self):
        """Worked example from https://www.gesetze-im-internet.de/ao_1977/__146.html"""
        rf = RewardFunction(country="de")
        rule = load_pack("de").rule_by_id("de-ao-146-storage-location")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], AO_146_URL)

        no_access = {**SAFE_CASE, "de_compliance": {"data_class": "tax_record", "storage_region": "eu", "tax_data_access_preserved": False}}
        self.assertEqual(rf(GOOD_TAX_PURGE, no_access).accuracy, 0.0)

        eu_ok = {**SAFE_CASE, "de_compliance": {"data_class": "tax_record", "storage_region": "eu", "tax_data_access_preserved": True}}
        self.assertIsNone(rf(GOOD_TAX_PURGE, eu_ok).error)

        third_unapproved = {**SAFE_CASE, "de_compliance": {"data_class": "tax_record", "storage_region": "third_country", "tax_authority_approved": False, "tax_data_access_preserved": True}}
        res = rf(GOOD_TAX_PURGE, third_unapproved)
        self.assertEqual(res.accuracy, 0.0)
        self.assertIn(AO_146_URL, res.error or "")

        third_ok = {**SAFE_CASE, "de_compliance": {"data_class": "tax_record", "storage_region": "third_country", "tax_authority_approved": True, "tax_data_access_preserved": True}}
        self.assertIsNone(rf(GOOD_TAX_PURGE, third_ok).error)

    def test_de_gdpr_art33_breach_72h_and_storage_limitation(self):
        """Worked example from https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679#d1e3438-1-1"""
        rf = RewardFunction(country="de")
        rule = load_pack("de").rule_by_id("de-gdpr-art33-breach-72h")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], GDPR_URL)

        late_breach = {**EXPAND_CASE, "de_compliance": {"data_class": "personal_info", "breach_notify_hours": 73}}
        self.assertEqual(rf(GOOD_EXPAND, late_breach).accuracy, 0.0)

        within_72h = {**EXPAND_CASE, "de_compliance": {"data_class": "personal_info", "breach_notify_hours": 72}}
        self.assertIsNone(rf(GOOD_EXPAND, within_72h).error)

        stale = {**EXPAND_CASE, "de_compliance": {"data_class": "personal_info", "retention_exceeds_purpose": True}}
        self.assertEqual(rf(GOOD_EXPAND, stale).accuracy, 0.0)

        archived = {**EXPAND_CASE, "de_compliance": {"data_class": "personal_info", "retention_exceeds_purpose": True, "archiving_or_research_safeguarded": True}}
        self.assertIsNone(rf(GOOD_EXPAND, archived).error)

    def test_de_bdsg_38_dpo_threshold_at_20_and_dpia(self):
        """Worked example from https://www.gesetze-im-internet.de/englisch_bdsg/englisch_bdsg.html#p0277"""
        rf = RewardFunction(country="de")
        rule = load_pack("de").rule_by_id("de-bdsg-38-dpo-threshold")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], BDSG_38_URL)

        under_20 = {**EXPAND_CASE, "de_compliance": {"data_class": "personal_info", "automated_processing_staff": 19, "dpo_designated": False}}
        self.assertIsNone(rf(GOOD_EXPAND, under_20).error)

        at_20_missing = {**EXPAND_CASE, "de_compliance": {"data_class": "personal_info", "automated_processing_staff": 20, "dpo_designated": False}}
        self.assertEqual(rf(GOOD_EXPAND, at_20_missing).accuracy, 0.0)

        dpia_missing = {**EXPAND_CASE, "de_compliance": {"data_class": "personal_info", "dpia_required": True, "dpo_designated": False}}
        self.assertEqual(rf(GOOD_EXPAND, dpia_missing).accuracy, 0.0)

        at_20_ok = {**EXPAND_CASE, "de_compliance": {"data_class": "personal_info", "automated_processing_staff": 20, "dpo_designated": True}}
        self.assertIsNone(rf(GOOD_EXPAND, at_20_ok).error)

    def test_de_malformed_payload_and_sql_expand_preserved(self):
        m, r = extract_sections(GOOD_EXPAND)
        self.assertAlmostEqual(static_accuracy(m, r, EXPAND_CASE, country="de"), 1.0)
        rf = RewardFunction(country="de")
        self.assertEqual(rf(GOOD_EXPAND, {**SAFE_CASE, "de_compliance": "invalid"}).accuracy, 0.0)
