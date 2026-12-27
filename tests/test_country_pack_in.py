# SPDX-License-Identifier: MIT
import json
import unittest
from pathlib import Path

from heros_rl import RewardFunction, UnknownCountryPackError, list_countries, load_pack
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
GOOD_SAFE = (
    "<think>Nullable add.</think>\n<answer>\nMIGRATION:\n"
    "ALTER TABLE users ADD COLUMN bio text;\nROLLBACK:\nALTER TABLE users DROP COLUMN bio;\n</answer>"
)
GOOD_EXPAND = (
    "<think>Expand backfill.</think>\n<answer>\nMIGRATION:\nALTER TABLE users ADD COLUMN display_name text;\n"
    "UPDATE users SET display_name = full_name;\nROLLBACK:\nALTER TABLE users DROP COLUMN display_name;\n</answer>"
)
GOOD_TAX_PURGE = (
    "<think>Purge expired books.</think>\n<answer>\nMIGRATION:\n"
    "CREATE TABLE ledger_archive AS SELECT * FROM accounting_entries;\n"
    "DELETE FROM accounting_entries WHERE fy_year < 2017;\n"
    "ROLLBACK:\nINSERT INTO accounting_entries SELECT * FROM ledger_archive;\n</answer>"
)
COMPANIES_ACT_URL = "https://e-book.icsi.edu/Actpagedisplay.aspx?PAGENAME=17511"
CERTIN_URL = "https://www.cert-in.org.in/PDF/CERT-In_Directions_70B_28.04.2022.pdf"
DPDP_URL = "https://www.meity.gov.in/static/uploads/2024/06/2bf1f0e9f04e6fb4f8fef35e82c42aa5.pdf"
RBI_FAQ_URL = "https://www.rbi.org.in/Scripts/FAQView.aspx?Id=130"


class IndiaCountryPackTests(unittest.TestCase):
    def test_default_base_preserved_and_unknown_raises(self):
        with self.assertRaises(UnknownCountryPackError):
            load_pack("xx")
        with self.assertRaises(UnknownCountryPackError):
            RewardFunction(country="invalid")
        self.assertEqual(RewardFunction().country, "base")

    def test_in_registered_and_default_expand_accuracy_unchanged(self):
        self.assertIn("in", list_countries())
        m, r = extract_sections(GOOD_EXPAND)
        self.assertAlmostEqual(static_accuracy(m, r, EXPAND_CASE, country="base"), 1.0)
        self.assertEqual(load_pack("in").country, "in")

    def test_in_companies_act_8y_books_boundary(self):
        """Worked example from https://e-book.icsi.edu/Actpagedisplay.aspx?PAGENAME=17511"""
        rf = RewardFunction(country="in")
        rule = load_pack("in").rule_by_id("in-companies-act-books-8y")
        self.assertEqual(rule["source_url"], COMPANIES_ACT_URL)
        self.assertEqual(rule["values"]["min_retention_tax_years"], 8)

        bad = rf(GOOD_TAX_PURGE, {**PURGE_CASE, "in_compliance": {"data_class": "tax_record", "retention_years": 7}})
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn("8", bad.error or "")
        ok = rf(GOOD_TAX_PURGE, {**PURGE_CASE, "in_compliance": {"data_class": "tax_record", "retention_years": 8}})
        self.assertGreater(ok.accuracy, 0.0)
        self.assertIsNone(ok.error)

    def test_in_certin_incident_6h_and_180d_logs(self):
        """Worked example from https://www.cert-in.org.in/PDF/CERT-In_Directions_70B_28.04.2022.pdf"""
        rf = RewardFunction(country="in")
        self.assertEqual(load_pack("in").rule_by_id("in-certin-incident-reporting-6h")["source_url"], CERTIN_URL)
        self.assertEqual(load_pack("in").rule_by_id("in-certin-ict-log-retention-180d")["source_url"], CERTIN_URL)

        bad_late = rf(GOOD_SAFE, {**SAFE_CASE, "in_compliance": {"data_class": "personal_info", "breach_notify_hours": 7}})
        self.assertEqual(bad_late.accuracy, 0.0)
        self.assertIn("6", bad_late.error or "")

        bad_days = rf(GOOD_SAFE, {**SAFE_CASE, "in_compliance": {"data_class": "personal_info", "log_retention_days": 179}})
        self.assertEqual(bad_days.accuracy, 0.0)
        self.assertIn("180", bad_days.error or "")

        bad_loc = rf(GOOD_SAFE, {**SAFE_CASE, "in_compliance": {"data_class": "personal_info", "log_retention_days": 180, "logs_stored_outside_india": True}})
        self.assertEqual(bad_loc.accuracy, 0.0)
        self.assertIn("Indian jurisdiction", bad_loc.error or "")

        ok = rf(GOOD_SAFE, {**SAFE_CASE, "in_compliance": {"data_class": "personal_info", "breach_notify_hours": 6, "log_retention_days": 180, "logs_stored_outside_india": False}})
        self.assertAlmostEqual(ok.accuracy, 1.0)

    def test_in_dpdp_erasure_and_rbi_payment_localisation(self):
        """Worked examples from DPDP Act 2023 Sec 8(7) and https://www.rbi.org.in/Scripts/FAQView.aspx?Id=130"""
        rf = RewardFunction(country="in")
        self.assertEqual(load_pack("in").rule_by_id("in-dpdp-erasure-storage-limitation")["source_url"], DPDP_URL)
        self.assertEqual(load_pack("in").rule_by_id("in-rbi-payment-data-localisation")["source_url"], RBI_FAQ_URL)

        bad_dpdp = rf(GOOD_SAFE, {**SAFE_CASE, "in_compliance": {"data_class": "personal_info", "retention_exceeds_purpose": True}})
        self.assertEqual(bad_dpdp.accuracy, 0.0)
        self.assertIn("DPDP", bad_dpdp.error or "")
        ok_law = rf(GOOD_SAFE, {**SAFE_CASE, "in_compliance": {"data_class": "personal_info", "retention_exceeds_purpose": True, "retention_mandated_by_law": True}})
        self.assertAlmostEqual(ok_law.accuracy, 1.0)

        bad_rbi = rf(GOOD_SAFE, {**SAFE_CASE, "in_compliance": {"data_class": "tax_record", "payment_system_data": True, "stored_outside_india": True}})
        self.assertEqual(bad_rbi.accuracy, 0.0)
        bad_hrs = rf(GOOD_SAFE, {**SAFE_CASE, "in_compliance": {"data_class": "tax_record", "payment_system_data": True, "offshore_processing_hours": 25}})
        self.assertEqual(bad_hrs.accuracy, 0.0)
        ok_rbi = rf(GOOD_SAFE, {**SAFE_CASE, "in_compliance": {"data_class": "tax_record", "retention_years": 8, "payment_system_data": True, "stored_outside_india": False, "offshore_processing_hours": 24}})
        self.assertAlmostEqual(ok_rbi.accuracy, 1.0)

    def test_in_empty_and_missing_compliance_fallback(self):
        rf = RewardFunction(country="in")
        empty = rf("", SAFE_CASE)
        self.assertEqual(empty.total, 0.0)
        self.assertIsNotNone(empty.error)
        self.assertAlmostEqual(rf(GOOD_SAFE, SAFE_CASE).accuracy, 1.0)

    def test_in_malformed_inputs_fail_loudly(self):
        rf = RewardFunction(country="in")
        for bad_case in (
            {**SAFE_CASE, "in_compliance": "not-a-dict"},
            {**SAFE_CASE, "in_compliance": {"data_class": "secret"}},
            {**SAFE_CASE, "in_compliance": {"data_class": "tax_record", "retention_years": True}},
            {**SAFE_CASE, "in_compliance": {"data_class": "personal_info", "breach_notify_hours": True}},
            {**SAFE_CASE, "in_compliance": {"data_class": "personal_info", "log_retention_days": "180"}},
            {**SAFE_CASE, "in_compliance": {"data_class": "tax_record", "payment_system_data": True, "offshore_processing_hours": False}},
        ):
            res = rf(GOOD_SAFE, bad_case)
            self.assertEqual(res.accuracy, 0.0)
            self.assertIn("malformed", (res.error or "").lower())

    def test_in_pack_metadata_and_source_urls_pinned(self):
        pack = load_pack("in")
        self.assertEqual((pack.country, pack.checked_on), ("in", "2026-12-07"))
        lock_path = Path(__file__).resolve().parent.parent / "sources.lock.json"
        lock_urls = {item["source_url"] for item in json.loads(lock_path.read_text(encoding="utf-8"))["sources"]}
        self.assertGreaterEqual(len(pack.rules), 5)
        for rule in pack.rules:
            self.assertTrue(rule["id"].startswith("in-") and rule["what_it_decides"] and rule["values"])
            self.assertEqual(rule["checked_on"], "2026-12-07")
            self.assertIn(rule["source_url"], lock_urls)


if __name__ == "__main__":
    unittest.main()
