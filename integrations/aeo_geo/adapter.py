from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256_json(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {label} ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} ({path}) must be a JSON object")
    return data


def load_rubric(rubric_path: Path) -> dict[str, Any]:
    """Load an aeo_geo rubric.json file and validate threshold bounds (0..100)."""
    rubric = _read_json(Path(rubric_path), "rubric")
    threshold = rubric.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not (0 <= threshold <= 100):
        raise ValueError(f"rubric threshold must be a number in 0..100, got {threshold!r}")
    return rubric


def load_country_pack(packs_dir: Path, country: str) -> dict[str, Any]:
    """Load an aeo_geo packs/<country>/rules.json file and index rules by id."""
    code = (country or "").strip().lower()
    if not code or not code.isalpha():
        raise ValueError(f"Invalid country code: {country!r}")
    pack = _read_json(Path(packs_dir) / code / "rules.json", f"country pack '{code}'")
    rules = pack.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError(f"Country pack '{code}' must define a non-empty rules list")
    indexed = {r["id"]: r for r in rules if isinstance(r, dict) and isinstance(r.get("id"), str)}
    return {**pack, "country": code, "rules_by_id": indexed}


def _validate_plan(plan: dict[str, Any]) -> None:
    plan_id = plan.get("plan_id")
    if not isinstance(plan_id, str) or not plan_id.strip():
        raise ValueError("plan_id must be a non-empty string")
    score = plan.get("overall_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not (0 <= score <= 100):
        raise ValueError(f"{plan_id}: overall_score must be a number in 0..100, got {score!r}")
    sla = plan.get("breach_sla_hours")
    if isinstance(sla, bool) or not isinstance(sla, (int, float)) or sla < 0:
        raise ValueError(f"{plan_id}: breach_sla_hours must be a non-negative number, got {sla!r}")


def evaluate_plan(plan: dict[str, Any], rubric: dict[str, Any], pack: dict[str, Any]) -> dict[str, Any]:
    """Gate one HEROS-RL migration plan against an aeo_geo rubric and country rule pack."""
    _validate_plan(plan)
    plan_id = plan["plan_id"].strip()
    country = pack["country"]
    rules_by_id: dict[str, dict[str, Any]] = pack["rules_by_id"]
    threshold = float(rubric["threshold"])
    reasons: list[str] = []
    code = "APPROVED"

    if float(plan["overall_score"]) < threshold:
        code = "LOW_AUDIT_SCORE"
        reasons.append(f"overall_score {plan['overall_score']} < rubric threshold {threshold}")
    else:
        disc_rule = rules_by_id.get(f"{country.upper()}-COMPANIES-DISCLOSURE")
        if plan.get("touches_public_site") and disc_rule:
            required = disc_rule.get("values", {}).get("required_fields", [])
            present = {str(x) for x in plan.get("disclosures_present", [])}
            missing = [f for f in required if f not in present]
            if missing:
                code = "MISSING_DISCLOSURE"
                reasons.append(f"missing disclosures: {', '.join(missing)}")

        cookie_rule = rules_by_id.get(f"{country.upper()}-PECR-REG6-COOKIES")
        if code == "APPROVED" and plan.get("adds_non_essential_tracking") and cookie_rule:
            if cookie_rule.get("values", {}).get("require_prior_consent_for_non_essential") and not plan.get("has_prior_consent"):
                code = "CONSENT_REQUIRED"
                reasons.append("non-essential tracking added without prior active consent")

        breach_rule = rules_by_id.get(f"{country.upper()}-GDPR-33-BREACH-72H")
        if code == "APPROVED" and breach_rule:
            max_hours = float(breach_rule.get("values", {}).get("max_notification_hours", 72))
            if float(plan["breach_sla_hours"]) > max_hours:
                code = "BREACH_SLA_EXCEEDED"
                reasons.append(f"breach_sla_hours {plan['breach_sla_hours']} > max {max_hours}")

    decision = {
        "plan_id": plan_id,
        "country": country,
        "approved": code == "APPROVED",
        "code": code,
        "reasons": reasons,
    }
    return {**decision, "receipt_sha256": _sha256_json(decision)}


def evaluate_batch(batch_path: Path, packs_dir: Path, rubric_path: Path) -> dict[str, Any]:
    """Evaluate a batch of migration plans and emit an order-invariant SHA-256 digest."""
    rubric = load_rubric(Path(rubric_path))
    data = _read_json(Path(batch_path), "batch")
    cases = data.get("cases")
    if not isinstance(cases, list):
        raise ValueError(f"batch ({batch_path}) must contain a 'cases' list")

    pack_cache: dict[str, dict[str, Any]] = {}
    decisions: list[dict[str, Any]] = []
    baseline_matched = 0
    matched = 0

    for case in cases:
        country = str(case.get("country", "")).strip().lower()
        if country not in pack_cache:
            pack_cache[country] = load_country_pack(Path(packs_dir), country)
        decision = evaluate_plan(case, rubric, pack_cache[country])
        decisions.append(decision)
        if case.get("expected_approved") is True:
            baseline_matched += 1
        if decision["approved"] == case.get("expected_approved") and decision["code"] == case.get("expected_code"):
            matched += 1

    approved_count = sum(1 for d in decisions if d["approved"])
    blocked_count = len(decisions) - approved_count
    ordered = sorted(decisions, key=lambda d: (d["country"], d["plan_id"], d["receipt_sha256"]))
    return {
        "plans_in": len(decisions),
        "plans_approved": approved_count,
        "plans_blocked": blocked_count,
        "baseline_matched": baseline_matched,
        "matched": matched,
        "decisions": decisions,
        "batch_digest_sha256": _sha256_json(ordered),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate HEROS-RL migration plans against aeo_geo packs and rubric.")
    parser.add_argument("--packs", required=True, type=Path, help="Path to aeo_geo packs/ directory")
    parser.add_argument("--rubric", required=True, type=Path, help="Path to aeo_geo rubric.json")
    parser.add_argument("--batch", required=True, type=Path, help="Path to migration batch JSON")
    args = parser.parse_args(argv)
    result = evaluate_batch(args.batch, args.packs, args.rubric)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
