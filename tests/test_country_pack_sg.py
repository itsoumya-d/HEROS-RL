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
    "old_schema": "TABLE invoices\nCOLUMN id bigint NOT_NULL",
    "target_schema": "TABLE invoices\nCOLUMN id bigint NOT_NULL",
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

GOOD_TAX_PURGE = """<think>Archive and purge old tax records after statutory window.</think>
<answer>
MIGRATION:
CREATE TABLE invoices_archive AS SELECT * FROM invoices;
DELETE FROM invoices WHERE ya_year < 2020;
ROLLBACK:
INSERT INTO invoices SELECT * FROM invoices_archive;
</answer>"""

IRAS_URL = "https://www.iras.gov.sg/taxes/corporate-income-tax/basics-of-corporate-income-tax/record-keeping-requirements"
BREACH_URL = "https://www.pdpc.gov.sg/organisations/e-services/report-your-organisations-data-breach"
OBLIGATIONS_URL = "https://www.pdpc.gov.sg/data-protection-obligations"


class SingaporeCountryPackTests(unittest.TestCase):
    def test_unknown_country_raises_and_default_base_preserved(self):
        with self.assertRaises(UnknownCountryPackError):
            load_pack("xx")
        with self.assertRaises(UnknownCountryPackError):
            RewardFunction(country="invalid")
        default_rf = RewardFunction()
        self.assertEqual(default_rf.country, "base")

    def test_sg_registered_and_default_expand_accuracy_unchanged(self):
        self.assertTrue({"base", "nz", "sg"}.issubset(set(list_countries())))
        m, r = extract_sections(GOOD_EXPAND)
        self.assertAlmostEqual(static_accuracy(m, r, EXPAND_CASE, country="base"), 1.0)

    def test_sg_iras_5y_tax_record_retention_boundary(self):
        """Worked example from https://www.iras.gov.sg/taxes/corporate-income-tax/basics-of-corporate-income-tax/record-keeping-requirements"""
        rf = RewardFunction(country="sg")
        rule = load_pack("sg").rule_by_id("sg-iras-record-retention-5y")
        self.assertIsNotNone(rule)
        self.assertEqual(rule["source_url"], IRAS_URL)
        self.assertEqual(rule["values"]["min_retention_tax_years"], 5)

        too_short = {**PURGE_CASE, "sg_compliance": {"data_class": "tax_record", "retention_years": 4}}
        bad = rf(GOOD_TAX_PURGE, too_short)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn("5", bad.error or "")

        exact_5y = {**PURGE_CASE, "sg_compliance": {"data_class": "tax_record", "retention_years": 5}}
        ok = rf(GOOD_TAX_PURGE, exact_5y)
        self.assertGreater(ok.accuracy, 0.0)
        self.assertIsNone(ok.error)

    def test_sg_pdpa_breach_3_calendar_days_window(self):
        """Worked example from https://www.pdpc.gov.sg/organisations/e-services/report-your-organisations-data-breach"""
        rf = RewardFunction(country="sg")
        late = {**SAFE_CASE, "sg_compliance": {"data_class": "personal_info", "breach_notify_days": 4}}
        bad = rf(GOOD_SAFE, late)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn("3", bad.error or "")

        on_time = {**SAFE_CASE, "sg_compliance": {"data_class": "personal_info", "breach_notify_days": 3}}
        ok = rf(GOOD_SAFE, on_time)
        self.assertAlmostEqual(ok.accuracy, 1.0)

    def test_sg_pdpa_breach_500_significant_scale_rule(self):
        """Worked example from https://www.pdpc.gov.sg/organisations/e-services/report-your-organisations-data-breach"""
        rf = RewardFunction(country="sg")
        rule = load_pack("sg").rule_by_id("sg-pdpa-breach-notification")
        self.assertEqual(rule["values"]["significant_scale_individuals"], 500)
        self.assertEqual(rule["source_url"], BREACH_URL)

        unreported = {
            **SAFE_CASE,
            "sg_compliance": {
                "data_class": "personal_info",
                "affected_individuals": 500,
                "breach_notified": False,
            },
        }
        bad = rf(GOOD_SAFE, unreported)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn("500", bad.error or "")

    def test_sg_pdpa_retention_limitation_blocks_over_retention(self):
        """Worked example from https://www.pdpc.gov.sg/data-protection-obligations"""
        rf = RewardFunction(country="sg")
        over_retained = {
            **SAFE_CASE,
            "sg_compliance": {"data_class": "personal_info", "retention_exceeds_purpose": True},
        }
        bad = rf(GOOD_SAFE, over_retained)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn("Retention Limitation", bad.error or "")
        self.assertEqual(load_pack("sg").rule_by_id("sg-pdpa-retention-limitation")["source_url"], OBLIGATIONS_URL)

    def test_sg_pdpa_transfer_limitation_requires_safeguard(self):
        """Worked example from https://www.pdpc.gov.sg/data-protection-obligations"""
        rf = RewardFunction(country="sg")
        blocked = rf(
            GOOD_SAFE,
            {**SAFE_CASE, "sg_compliance": {"data_class": "personal_info", "overseas_transfer": True, "overseas_safeguard": ""}},
        )
        self.assertEqual(blocked.accuracy, 0.0)
        self.assertIn("Transfer Limitation", blocked.error or "")

        allowed = rf(
            GOOD_SAFE,
            {
                **SAFE_CASE,
                "sg_compliance": {
                    "data_class": "personal_info",
                    "overseas_transfer": True,
                    "overseas_safeguard": "comparable_contract",
                },
            },
        )
        self.assertAlmostEqual(allowed.accuracy, 1.0)

    def test_sg_malformed_payload_and_bool_rejected(self):
        rf = RewardFunction(country="sg")
        bad_payload = rf(GOOD_SAFE, {**SAFE_CASE, "sg_compliance": "not-a-dict"})
        self.assertEqual(bad_payload.accuracy, 0.0)
        self.assertIn("malformed", (bad_payload.error or "").lower())

        bool_days = rf(GOOD_SAFE, {**SAFE_CASE, "sg_compliance": {"data_class": "personal_info", "breach_notify_days": True}})
        self.assertEqual(bool_days.accuracy, 0.0)
        self.assertIn("malformed", (bool_days.error or "").lower())


if __name__ == "__main__":
    unittest.main()
