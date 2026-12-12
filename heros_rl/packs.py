# SPDX-License-Identifier: MIT
"""Country rule-pack loader and compliance checks for migration rewards."""

from __future__ import annotations

import json
import os
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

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


def _check_de_tax_record(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    """Validate German Fiscal Code (AO) § 147 retention and § 146 storage location rules."""
    ret_rule = pack.rule_by_id("de-ao-147-retention")
    if ret_rule:
        vals = ret_rule["values"]
        cat_years = {
            "books_statements": int(vals["books_and_statements_years"]),
            "booking_vouchers": int(vals["booking_vouchers_years"]),
            "other_tax": int(vals["other_tax_records_years"]),
        }
        category = str(meta.get("record_category", "books_statements"))
        if category not in cat_years:
            return False, f"Malformed record_category {category!r}; expected one of {sorted(cat_years)}"
        retention = meta.get("retention_years")
        if retention is not None:
            if isinstance(retention, bool) or not isinstance(retention, (int, float)):
                return False, "Malformed retention_years: expected numeric years"
            min_years = cat_years[category]
            if retention < min_years:
                return (
                    False,
                    f"AO § 147(3) ({ret_rule['source_url']}): {category} retention_years={retention} "
                    f"is under required {min_years} years",
                )

    loc_rule = pack.rule_by_id("de-ao-146-storage-location")
    if loc_rule:
        vals = loc_rule["values"]
        region = meta.get("storage_region")
        if region is not None:
            norm_region = str(region).strip().lower()
            allowed = set(vals["allowed_unapproved_regions"])
            if not meta.get("tax_data_access_preserved", True):
                return (
                    False,
                    f"AO § 146(2a) ({loc_rule['source_url']}): data access under AO § 147(6) must stay preserved",
                )
            if norm_region not in allowed and not meta.get("tax_authority_approved", False):
                return (
                    False,
                    f"AO § 146(2b) ({loc_rule['source_url']}): storage_region={region!r} outside {sorted(allowed)} "
                    "requires competent tax-authority approval",
                )
    return True, None


def _check_de_personal_info(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    """Validate EU GDPR Art. 5/33 and German BDSG § 38 DPO designation rules."""
    breach = pack.rule_by_id("de-gdpr-art33-breach-72h")
    if breach:
        notify_hours = meta.get("breach_notify_hours")
        if notify_hours is not None:
            if isinstance(notify_hours, bool) or not isinstance(notify_hours, (int, float)):
                return False, "Malformed breach_notify_hours: expected hours <= 72"
            max_hours = int(breach["values"]["max_breach_notify_hours"])
            if notify_hours <= 0 or notify_hours > max_hours:
                return (
                    False,
                    f"EU GDPR Art. 33 ({breach['source_url']}): breach notification must be within "
                    f"{max_hours} hours (got {notify_hours})",
                )

    storage = pack.rule_by_id("de-gdpr-art5-storage-limitation")
    if storage and meta.get("retention_exceeds_purpose"):
        if not meta.get("archiving_or_research_safeguarded", False):
            return (
                False,
                f"EU GDPR Art. 5(1)(e) ({storage['source_url']}): personal data retention beyond purpose "
                "requires Article 89(1) archiving/research safeguards",
            )

    dpo = pack.rule_by_id("de-bdsg-38-dpo-threshold")
    if dpo:
        vals = dpo["values"]
        threshold = int(vals["min_automated_staff_for_mandatory_dpo"])
        staff = meta.get("automated_processing_staff")
        if staff is not None and (isinstance(staff, bool) or not isinstance(staff, (int, float))):
            return False, "Malformed automated_processing_staff: expected integer count"
        needs_dpo = bool(
            (staff is not None and staff >= threshold)
            or (vals.get("require_dpo_on_art35_dpia") and meta.get("dpia_required", False))
        )
        if needs_dpo and not meta.get("dpo_designated", False):
            return (
                False,
                f"BDSG § 38(1) ({dpo['source_url']}): Data Protection Officer required at >= {threshold} "
                "automated processing staff or Art. 35 DPIA",
            )
    return True, None


def _require_nonbool_number(meta: dict[str, Any], field: str, desc: str) -> float | None:
    value = meta.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Malformed {field}: expected {desc}")
    return float(value)


def _check_in_payment_localisation(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    rbi = pack.rule_by_id("in-rbi-payment-data-localisation")
    if not rbi or not meta.get("payment_system_data"):
        return True, None
    if rbi["values"].get("store_only_in_india") and meta.get("stored_outside_india"):
        return (
            False,
            f"RBI Payment Data Localisation ({rbi['source_url']}): payment_system_data "
            "must be stored only in India",
        )
    max_hours = int(rbi["values"]["max_offshore_processing_hours"])
    try:
        proc_hours = _require_nonbool_number(
            meta, "offshore_processing_hours", f"hours <= {max_hours}"
        )
    except ValueError as exc:
        return False, str(exc)
    if proc_hours is not None and (proc_hours < 0 or proc_hours > max_hours):
        return (
            False,
            f"RBI Payment Data Localisation ({rbi['source_url']}): offshore processing "
            f"must delete foreign copy within {max_hours} hours (got {proc_hours})",
        )
    return True, None


def _check_in_tax_record(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    """Validate India Companies Act Sec 128(5) books retention and RBI localisation."""
    rule = pack.rule_by_id("in-companies-act-books-8y")
    if rule:
        min_years = int(rule["values"]["min_retention_tax_years"])
        try:
            retention = _require_nonbool_number(
                meta, "retention_years", "number of financial years"
            )
        except ValueError as exc:
            return False, str(exc)
        if retention is not None and retention < min_years:
            return (
                False,
                f"Companies Act Sec 128(5) ({rule['source_url']}): tax_record "
                f"retention_years={retention} is under required {min_years} financial years",
            )
    return _check_in_payment_localisation(meta, pack)


def _check_in_personal_info(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    """Validate India CERT-In, DPDP Act Sec 8(7), and RBI localisation rules."""
    inc = pack.rule_by_id("in-certin-incident-reporting-6h")
    if inc:
        max_hours = int(inc["values"]["max_breach_notify_hours"])
        try:
            hours = _require_nonbool_number(meta, "breach_notify_hours", f"hours <= {max_hours}")
        except ValueError as exc:
            return False, str(exc)
        if hours is not None and (hours <= 0 or hours > max_hours):
            return (
                False,
                f"CERT-In Directions ({inc['source_url']}): cyber incident reporting must be "
                f"within {max_hours} hours (got {hours})",
            )

    logs = pack.rule_by_id("in-certin-ict-log-retention-180d")
    if logs:
        min_days = int(logs["values"]["min_log_retention_days"])
        try:
            days = _require_nonbool_number(meta, "log_retention_days", "rolling retention days")
        except ValueError as exc:
            return False, str(exc)
        if days is not None and days < min_days:
            return (
                False,
                f"CERT-In Directions ({logs['source_url']}): log_retention_days={days} is under "
                f"required {min_days} days",
            )
        if logs["values"].get("require_indian_jurisdiction_logs") and meta.get(
            "logs_stored_outside_india"
        ):
            return (
                False,
                f"CERT-In Directions ({logs['source_url']}): ICT logs must be maintained within "
                "Indian jurisdiction",
            )

    dpdp = pack.rule_by_id("in-dpdp-erasure-storage-limitation")
    if dpdp and meta.get("retention_exceeds_purpose") and not meta.get(
        "retention_mandated_by_law", False
    ):
        return (
            False,
            f"DPDP Act Sec 8(7) ({dpdp['source_url']}): erase personal data once purpose ends "
            "or consent is withdrawn unless retention is mandated by law",
        )
    return _check_in_payment_localisation(meta, pack)


def _check_nl_tax_record(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    """Validate Netherlands business records retention and digital accessibility."""
    rule = pack.rule_by_id("nl-rvo-business-records-retention")
    if not rule:
        return True, None
    vals = rule["values"]
    url = rule["source_url"]
    if vals.get("require_accessible_digital_records"):
        if meta.get("only_printed_copy") or not meta.get("digital_files_accessible", True):
            return (
                False,
                f"NL Business Records ({url}): digital files and programs must stay accessible "
                "for inspection (printed-only copies do not comply)",
            )
    cat = str(meta.get("record_category") or "general").strip().lower()
    required = (
        int(vals["immovable_property_and_oss_years"])
        if cat in {"immovable_property", "oss_union_scheme"}
        else int(vals["min_retention_years"])
    )
    try:
        retention = _require_nonbool_number(meta, "retention_years", "retention years")
    except ValueError as exc:
        return False, str(exc)
    if retention is not None and retention < required:
        return (
            False,
            f"NL Business Records ({url}): {cat} retention_years={retention} is under "
            f"required {required} years",
        )
    return True, None


def _check_nl_personal_info(
    meta: dict[str, Any], pack: RulePack
) -> tuple[bool, str | None]:
    """Validate Netherlands GDPR/AVG breach reporting, transfers, processing register, and DPIA."""
    breach = pack.rule_by_id("nl-avg-breach-72h-and-register")
    if breach:
        vals = breach["values"]
        max_hours = int(vals["max_breach_notify_hours"])
        try:
            hours = _require_nonbool_number(meta, "breach_notify_hours", f"hours <= {max_hours}")
        except ValueError as exc:
            return False, str(exc)
        if hours is not None:
            if hours <= 0 or hours > max_hours:
                return (
                    False,
                    f"NL GDPR/AVG ({breach['source_url']}): notify Dutch DPA within "
                    f"{max_hours} hours (got {hours})",
                )
            if vals.get("require_internal_breach_register") and not meta.get(
                "breach_registered_internally", True
            ):
                return (
                    False,
                    f"NL GDPR/AVG ({breach['source_url']}): all personal data breaches "
                    "must be registered internally",
                )

    storage = pack.rule_by_id("nl-avg-storage-and-eea-transfer")
    if storage:
        vals = storage["values"]
        url = storage["source_url"]
        if not vals.get("allow_retention_exceeding_purpose", False) and meta.get(
            "retention_exceeds_purpose"
        ):
            return (
                False,
                f"NL GDPR/AVG ({url}): personal data must not be kept longer than necessary",
            )
        region = meta.get("transfer_region")
        if region is not None:
            norm_region = str(region).strip().lower()
            allowed = set(vals["allowed_unapproved_regions"])
            if (
                vals.get("non_eea_requires_adequacy_or_safeguard", True)
                and norm_region not in allowed
                and not meta.get("adequacy_or_safeguard", False)
            ):
                return (
                    False,
                    f"NL GDPR/AVG ({url}): transfer_region={region!r} outside {sorted(allowed)} "
                    "requires EU adequacy or appropriate safeguard",
                )

    reg = pack.rule_by_id("nl-avg-processing-register")
    if reg:
        threshold = int(reg["values"]["staff_threshold_gt"])
        try:
            staff = _require_nonbool_number(meta, "staff_count", "staff count")
        except ValueError as exc:
            return False, str(exc)
        needs_register = bool(
            (staff is not None and staff > threshold)
            or meta.get("regular_processing", False)
            or meta.get("high_risk_processing", False)
            or meta.get("special_or_criminal_data", False)
        )
        if needs_register and not meta.get("processing_register_kept", False):
            return (
                False,
                f"NL Processing Register ({reg['source_url']}): register required for "
                f">{threshold} staff or regular/high-risk/special personal data",
            )

    dpia = pack.rule_by_id("nl-avg-dpia-two-criteria")
    if dpia:
        vals = dpia["values"]
        min_criteria = int(vals["min_dpia_criteria_count"])
        try:
            criteria = _require_nonbool_number(meta, "dpia_criteria_count", "DPIA criteria count")
        except ValueError as exc:
            return False, str(exc)
        if criteria is not None and criteria >= min_criteria:
            if not meta.get("dpia_completed", False):
                return (
                    False,
                    f"NL DPIA ({dpia['source_url']}): DPIA required when >= {min_criteria} "
                    f"criteria apply (got {int(criteria)})",
                )
            if (
                vals.get("require_ap_consultation_on_unmitigated_high_risk", True)
                and meta.get("unmitigated_high_risk", False)
                and not meta.get("ap_consulted", False)
            ):
                return (
                    False,
                    f"NL DPIA ({dpia['source_url']}): consult Dutch DPA (AP) when DPIA "
                    "shows unmitigated high risk",
                )
    return True, None


_COUNTRY_CHECKERS = {
    "nz": ("nz_compliance", _check_nz_tax_record, _check_nz_personal_info),
    "sg": ("sg_compliance", _check_sg_tax_record, _check_sg_personal_info),
    "gb": ("gb_compliance", _check_gb_tax_record, _check_gb_personal_info),
    "de": ("de_compliance", _check_de_tax_record, _check_de_personal_info),
    "in": ("in_compliance", _check_in_tax_record, _check_in_personal_info),
    "nl": ("nl_compliance", _check_nl_tax_record, _check_nl_personal_info),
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


def _resolve_timezone(tz_name: str | None = None) -> tuple[Any, str]:
    chosen = tz_name or os.environ.get("HEROS_TIMEZONE") or os.environ.get("TZ")
    if chosen:
        try:
            return ZoneInfo(chosen), chosen
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown timezone {chosen!r}") from exc
    local_now = datetime.now().astimezone()
    tz = local_now.tzinfo or ZoneInfo("UTC")
    return tz, local_now.tzname() or "local"


def check_pack_freshness(
    country: str,
    checked_on: str,
    tz_name: str | None = None,
    watch_path: Path | None = None,
) -> list[str]:
    """Compare country pack checked_on against watch/latest.json and warn if stale."""
    tz, label = _resolve_timezone(tz_name)
    target = watch_path or (Path(__file__).resolve().parent.parent / "watch" / "latest.json")
    if not target.is_file() or not checked_on:
        return []
    try:
        sources = (json.loads(target.read_text(encoding="utf-8")).get("sources") or {})
    except (OSError, json.JSONDecodeError):
        return []

    norm_country = country.strip().lower()
    stale: list[str] = []
    for url, entry in sources.items():
        if not isinstance(entry, dict):
            continue
        if str(entry.get("country") or "").strip().lower() != norm_country:
            continue
        raw_changed = str(entry.get("changed_at") or "")
        if not raw_changed:
            continue
        try:
            dt = datetime.fromisoformat(raw_changed)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=ZoneInfo("UTC"))
            changed_day = dt.astimezone(tz).date().isoformat()
        except ValueError:
            changed_day = raw_changed[:10]
        if checked_on < changed_day:
            msg = (
                f"Source '{entry.get('id', url)}' for pack '{norm_country}' changed on {changed_day} ({label}), "
                f"newer than rules checked_on={checked_on}. Review watch/{norm_country}/ before updating rules."
            )
            stale.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
    return stale
