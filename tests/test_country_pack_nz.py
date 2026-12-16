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

GOOD_RETENTION_PURGE = """<think>Purge expired ledger rows after retention window.</think>
<answer>
MIGRATION:
CREATE TABLE invoices_archive AS SELECT * FROM invoices;
DELETE FROM invoices WHERE tax_year < 2019;
ROLLBACK:
INSERT INTO invoices SELECT * FROM invoices_archive;
</answer>"""


class CountryPackTests(unittest.TestCase):
    def test_unknown_or_empty_country_raises(self):
        with self.assertRaises(UnknownCountryPackError):
            load_pack("zz")
        with self.assertRaises(UnknownCountryPackError):
            load_pack("")
        with self.assertRaises(UnknownCountryPackError):
            RewardFunction(country="unknown")

    def test_base_pack_matches_legacy_defaults(self):
        self.assertTrue({"base", "nz"}.issubset(set(list_countries())))
        default_reward = RewardFunction()
        base_reward = RewardFunction(country="base")
        self.assertEqual(default_reward.country, "base")
        self.assertAlmostEqual(
            default_reward(GOOD_SAFE, SAFE_CASE).total,
            base_reward(GOOD_SAFE, SAFE_CASE).total,
        )
        m, r = extract_sections(GOOD_EXPAND)
        self.assertAlmostEqual(static_accuracy(m, r, EXPAND_CASE, country="base"), 1.0)

    def test_nz_ird_rejects_early_tax_purge_under_7_years(self):
        """Worked example from https://www.ird.govt.nz/managing-my-tax/record-keeping"""
        nz = RewardFunction(country="nz")
        pack = load_pack("nz")
        ird_rule = next(r for r in pack.rules if r["id"] == "nz-ird-record-retention-7y")
        self.assertEqual(
            ird_rule["source_url"],
            "https://www.ird.govt.nz/managing-my-tax/record-keeping",
        )
        bad_case = {
            **PURGE_CASE,
            "nz_compliance": {
                "data_class": "tax_record",
                "retention_years": 5,
                "language": "English",
            },
        }
        bad_out = nz(GOOD_RETENTION_PURGE, bad_case)
        self.assertEqual(bad_out.accuracy, 0.0)
        self.assertIn("7", bad_out.error or "")

        good_case = {
            **PURGE_CASE,
            "nz_compliance": {
                "data_class": "tax_record",
                "retention_years": 7,
                "language": "English",
            },
        }
        good_out = nz(GOOD_RETENTION_PURGE, good_case)
        self.assertGreater(good_out.accuracy, 0.0)
        self.assertIsNone(good_out.error)

    def test_nz_ird_offshore_storage_requires_approval(self):
        """Worked example from https://www.ird.govt.nz/managing-my-tax/record-keeping"""
        nz = RewardFunction(country="nz")
        unapproved = {
            **SAFE_CASE,
            "nz_compliance": {
                "data_class": "tax_record",
                "retention_years": 7,
                "language": "Māori",
                "offshore_storage": True,
                "ird_offshore_approved": False,
            },
        }
        res_bad = nz(GOOD_SAFE, unapproved)
        self.assertEqual(res_bad.accuracy, 0.0)
        self.assertIn("IRD", res_bad.error or "")

        approved = {
            **unapproved,
            "nz_compliance": {**unapproved["nz_compliance"], "ird_offshore_approved": True},
        }
        res_ok = nz(GOOD_SAFE, approved)
        self.assertAlmostEqual(res_ok.accuracy, 1.0)

    def test_nz_ipp12_cross_border_requires_safeguard(self):
        """Worked example from https://www.privacy.org.nz/privacy-principles/12/"""
        nz = RewardFunction(country="nz")
        no_safeguard = {
            **SAFE_CASE,
            "nz_compliance": {
                "data_class": "personal_info",
                "offshore_disclosure": True,
                "offshore_safeguard": "",
            },
        }
        bad = nz(GOOD_SAFE, no_safeguard)
        self.assertEqual(bad.accuracy, 0.0)
        self.assertIn("IPP 12", bad.error or "")

        with_safeguard = {
            **SAFE_CASE,
            "nz_compliance": {
                "data_class": "personal_info",
                "offshore_disclosure": True,
                "offshore_safeguard": "comparable_safeguards",
            },
        }
        ok = nz(GOOD_SAFE, with_safeguard)
        self.assertAlmostEqual(ok.accuracy, 1.0)

    def test_nz_ipp9_indefinite_retention_blocked(self):
        """Worked example from https://www.privacy.org.nz/privacy-principles/9/"""
        nz = RewardFunction(country="nz")
        over_retained = {
            **SAFE_CASE,
            "nz_compliance": {
                "data_class": "personal_info",
                "retention_exceeds_purpose": True,
            },
        }
        res = nz(GOOD_SAFE, over_retained)
        self.assertEqual(res.accuracy, 0.0)
        self.assertIn("IPP 9", res.error or "")

    def test_nz_ipp5_breach_window_and_garbage_input(self):
        """Worked example from https://www.privacy.org.nz/privacy-principles/5/"""
        nz = RewardFunction(country="nz")
        late_notify = {
            **SAFE_CASE,
            "nz_compliance": {
                "data_class": "personal_info",
                "breach_notify_hours": 96,
            },
        }
        res_late = nz(GOOD_SAFE, late_notify)
        self.assertEqual(res_late.accuracy, 0.0)
        self.assertIn("72", res_late.error or "")

        garbage_payload = {**SAFE_CASE, "nz_compliance": "not-a-dict"}
        res_garbage = nz(GOOD_SAFE, garbage_payload)
        self.assertEqual(res_garbage.accuracy, 0.0)
        self.assertIn("malformed", (res_garbage.error or "").lower())


if __name__ == "__main__":
    unittest.main()
