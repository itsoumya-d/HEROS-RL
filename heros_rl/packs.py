# SPDX-License-Identifier: MIT
"""Country rule-pack loader and compliance checks for migration rewards."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_COUNTRY = "base"
_COUNTRY_RE = re.compile(r"^[a-z]{2,8}$")


class UnknownCountryPackError(ValueError):
    """Raised when a requested country pack does not exist or is invalid."""


@dataclass(frozen=True)
class RulePack:
    """Compiled rule pack loaded from packs/<country>/rules.json."""

    country: str
    name: str
    checked_on: str
    sql_rules: dict[str, Any]
    rules: tuple[dict[str, Any], ...]
    destructive_re: re.Pattern[str]
    allowed_start_re: re.Pattern[str]

    def rule_by_id(self, rule_id: str) -> dict[str, Any] | None:
        for rule in self.rules:
            if rule.get("id") == rule_id:
                return rule
        return None


def _default_packs_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "packs"


def list_countries(packs_dir: Path | None = None) -> list[str]:
    root = packs_dir or _default_packs_dir()
    if not root.is_dir():
        return []
    return sorted(
        entry.name
        for entry in root.iterdir()
        if entry.is_dir() and (entry / "rules.json").is_file()
    )


def load_pack(country: str = DEFAULT_COUNTRY, packs_dir: Path | None = None) -> RulePack:
    if not isinstance(country, str):
        raise UnknownCountryPackError(
            f"Country pack must be a string; got {type(country).__name__}"
        )
    normalized = country.strip().lower()
    available = list_countries(packs_dir)
    if not normalized or not _COUNTRY_RE.match(normalized):
        raise UnknownCountryPackError(
            f"Unknown country pack {country!r}. Available: {', '.join(available) or 'none'}"
        )

    root = packs_dir or _default_packs_dir()
    path = root / normalized / "rules.json"
    if not path.is_file():
        raise UnknownCountryPackError(
            f"Unknown country pack {normalized!r}. Available: {', '.join(available) or 'none'}"
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    sql_rules = data["sql_rules"]
    destructive_re = re.compile(
        r"\b(" + "|".join(sql_rules["destructive_patterns"]) + r")\b",
        re.IGNORECASE,
    )
    allowed_start_re = re.compile(
        r"^\s*(" + "|".join(sql_rules["allowed_starts"]) + r")\b",
        re.IGNORECASE,
    )
    return RulePack(
        country=str(data["country"]),
        name=str(data.get("name", normalized)),
        checked_on=str(data.get("checked_on", "")),
        sql_rules=sql_rules,
        rules=tuple(data.get("rules", [])),
        destructive_re=destructive_re,
        allowed_start_re=allowed_start_re,
    )


def _check_nz_tax_record(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    rule = pack.rule_by_id("nz-ird-record-retention-7y")
    if not rule:
        return True, None
    values = rule["values"]
    min_years = int(values["min_retention_tax_years"])
    retention = meta.get("retention_years")
    if retention is not None:
        if isinstance(retention, bool) or not isinstance(retention, (int, float)):
            return False, "Malformed retention_years: expected number of tax years"
        if retention < min_years:
            return (
                False,
                f"IRD rule ({rule['source_url']}): tax_record retention_years={retention} "
                f"is under required {min_years} tax years",
            )

    language = meta.get("language")
    if language is not None and not meta.get("ird_language_approved", False):
        if language not in values["allowed_languages"]:
            return (
                False,
                f"IRD rule ({rule['source_url']}): language {language!r} requires "
                f"Inland Revenue approval outside {values['allowed_languages']}",
            )

    if meta.get("offshore_storage") and values.get("require_offshore_ird_approval"):
        if not meta.get("ird_offshore_approved", False):
            return (
                False,
                f"IRD rule ({rule['source_url']}): offshore/cloud tax_record storage "
                "requires IRD approval",
            )
    return True, None


def _check_nz_personal_info(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    ipp5 = pack.rule_by_id("nz-privacy-ipp5-storage-breach")
    if ipp5:
        notify_hours = meta.get("breach_notify_hours")
        if notify_hours is not None:
            if isinstance(notify_hours, bool) or not isinstance(notify_hours, (int, float)):
                return False, "Malformed breach_notify_hours: expected hours <= 72"
            max_hours = int(ipp5["values"]["max_breach_notify_hours"])
            if notify_hours <= 0 or notify_hours > max_hours:
                return (
                    False,
                    f"Privacy Act IPP 5 ({ipp5['source_url']}): serious breach notification "
                    f"must be within {max_hours} hours (got {notify_hours})",
                )

    ipp9 = pack.rule_by_id("nz-privacy-ipp9-retention-limit")
    if ipp9 and meta.get("retention_exceeds_purpose"):
        return (
            False,
            f"Privacy Act IPP 9 ({ipp9['source_url']}): personal information kept "
            "longer than required for lawful purpose",
        )

    ipp12 = pack.rule_by_id("nz-privacy-ipp12-cross-border")
    if ipp12 and meta.get("offshore_disclosure"):
        safeguard = meta.get("offshore_safeguard")
        allowed = set(ipp12["values"]["allowed_offshore_safeguards"])
        if not isinstance(safeguard, str) or safeguard not in allowed:
            return (
                False,
                f"Privacy Act IPP 12 ({ipp12['source_url']}): offshore personal_info "
                f"disclosure requires safeguard in {sorted(allowed)}",
            )
    return True, None


def _check_sg_tax_record(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    rule = pack.rule_by_id("sg-iras-record-retention-5y")
    if not rule:
        return True, None
    min_years = int(rule["values"]["min_retention_tax_years"])
    retention = meta.get("retention_years")
    if retention is not None:
        if isinstance(retention, bool) or not isinstance(retention, (int, float)):
            return False, "Malformed retention_years: expected number of years"
        if retention < min_years:
            return (
                False,
                f"IRAS rule ({rule['source_url']}): tax_record retention_years={retention} "
                f"is under required {min_years} years from Year of Assessment",
            )
    return True, None


def _check_sg_personal_info(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    breach = pack.rule_by_id("sg-pdpa-breach-notification")
    if breach:
        max_days = int(breach["values"]["max_breach_notify_days"])
        scale_threshold = int(breach["values"]["significant_scale_individuals"])
        notify_days = meta.get("breach_notify_days")
        if notify_days is not None:
            if isinstance(notify_days, bool) or not isinstance(notify_days, (int, float)):
                return False, "Malformed breach_notify_days: expected calendar days <= 3"
            if notify_days <= 0 or notify_days > max_days:
                return (
                    False,
                    f"PDPA Data Breach Obligation ({breach['source_url']}): notification must "
                    f"be within {max_days} calendar days (got {notify_days})",
                )
        affected = meta.get("affected_individuals")
        if affected is not None:
            if isinstance(affected, bool) or not isinstance(affected, (int, float)):
                return False, "Malformed affected_individuals: expected non-negative count"
            if affected >= scale_threshold and not meta.get("breach_notified", False):
                return (
                    False,
                    f"PDPA Data Breach Obligation ({breach['source_url']}): breach affecting "
                    f"{scale_threshold} or more individuals requires PDPC notification",
                )

    retention_rule = pack.rule_by_id("sg-pdpa-retention-limitation")
    if retention_rule and meta.get("retention_exceeds_purpose"):
        return (
            False,
            f"PDPA Retention Limitation ({retention_rule['source_url']}): cease retention "
            "when personal data is no longer needed for business or legal purpose",
        )

    transfer_rule = pack.rule_by_id("sg-pdpa-transfer-limitation")
    if transfer_rule and meta.get("overseas_transfer"):
        safeguard = meta.get("overseas_safeguard")
        allowed = set(transfer_rule["values"]["allowed_overseas_safeguards"])
        if not isinstance(safeguard, str) or safeguard not in allowed:
            return (
                False,
                f"PDPA Transfer Limitation ({transfer_rule['source_url']}): overseas "
                f"transfer requires safeguard in {sorted(allowed)}",
            )
    return True, None


def _check_gb_tax_record(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    """Validate UK HMRC company and accounting record retention and notice rules."""
    rule = pack.rule_by_id("gb-hmrc-company-records-6y")
    if not rule:
        return True, None
    values = rule["values"]
    min_years = int(values["min_retention_tax_years"])
    retention = meta.get("retention_years")
    if retention is not None:
        if isinstance(retention, bool) or not isinstance(retention, (int, float)):
            return False, "Malformed retention_years: expected number of financial years"
        if retention < min_years:
            return (
                False,
                f"HMRC rule ({rule['source_url']}): tax_record retention_years={retention} "
                f"is under required {min_years} years from last financial year",
            )

    if meta.get("kept_away_from_registered_office") and values.get(
        "require_companies_house_location_notice"
    ):
        if not meta.get("companies_house_notified", False):
            return (
                False,
                f"HMRC/Companies House rule ({rule['source_url']}): keeping records away from "
                "registered office requires notifying Companies House",
            )
    return True, None


def _check_gb_personal_info(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    """Validate UK GDPR breach notification, storage limitation, and transfer rules."""
    breach = pack.rule_by_id("gb-ukgdpr-breach-notification-72h")
    if breach:
        notify_hours = meta.get("breach_notify_hours")
        if notify_hours is not None:
            if isinstance(notify_hours, bool) or not isinstance(notify_hours, (int, float)):
                return False, "Malformed breach_notify_hours: expected hours <= 72"
            max_hours = int(breach["values"]["max_breach_notify_hours"])
            if notify_hours <= 0 or notify_hours > max_hours:
                return (
                    False,
                    f"UK GDPR / ICO ({breach['source_url']}): breach reporting must be "
                    f"within {max_hours} hours (got {notify_hours})",
                )

    storage = pack.rule_by_id("gb-ukgdpr-storage-limitation")
    if storage and meta.get("retention_exceeds_purpose"):
        if not meta.get("archiving_or_research_safeguarded", False):
            return (
                False,
                f"UK GDPR Storage limitation ({storage['source_url']}): personal data must not "
                "be kept longer than needed without Article 89(1) archiving/research safeguards",
            )

    transfer = pack.rule_by_id("gb-ukgdpr-international-transfers")
    if transfer and meta.get("restricted_transfer"):
        mechanism = meta.get("transfer_mechanism")
        allowed = set(transfer["values"]["allowed_transfer_mechanisms"])
        if not isinstance(mechanism, str) or mechanism not in allowed:
            return (
                False,
                f"UK GDPR restricted transfer ({transfer['source_url']}): requires transfer "
                f"mechanism in {sorted(allowed)}",
            )
    return True, None


_COUNTRY_CHECKERS = {
    "nz": ("nz_compliance", _check_nz_tax_record, _check_nz_personal_info),
    "sg": ("sg_compliance", _check_sg_tax_record, _check_sg_personal_info),
    "gb": ("gb_compliance", _check_gb_tax_record, _check_gb_personal_info),
}


def evaluate_country_compliance(
    migration: str, case: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    """Validate country-specific governance rules against a migration case."""
    if not pack.rules or pack.country not in _COUNTRY_CHECKERS:
        return True, None

    payload_key, check_tax, check_personal = _COUNTRY_CHECKERS[pack.country]
    if payload_key not in case:
        return True, None

    meta = case[payload_key]
    if not isinstance(meta, dict):
        return False, f"Malformed {payload_key} payload: expected mapping"

    data_class = meta.get("data_class")
    if data_class == "tax_record":
        return check_tax(meta, pack)
    if data_class == "personal_info":
        return check_personal(meta, pack)
    if data_class is not None:
        return False, f"Malformed {payload_key} data_class {data_class!r}"
    return True, None
