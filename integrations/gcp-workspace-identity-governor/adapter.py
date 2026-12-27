# SPDX-License-Identifier: MIT
"""Adapter combining HEROS-RL migration scoring with gcp-workspace-identity-governor.

Calls gcp-workspace-identity-governor strictly through its public CLI modules
(governor.service_auth_api, governor.mcp_gateway_policy) and read-only
packs/<country>/rules.json files, or an exported JSON snapshot file. Zero code
is copied from gcp-workspace-identity-governor.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from heros_rl.packs import UnknownCountryPackError
from heros_rl.rewards import RewardFunction

OVERPRIVILEGED_ROLES = frozenset({"roles/owner", "roles/editor", "cluster-admin"})
REQUIRED_MIGRATION_SCOPE = "db:migrate"


class IdentityGovernorClientError(RuntimeError):
    """Raised when gcp-workspace-identity-governor cannot be read or fails contract checks."""


def _run_governor_module(repo: Path, module: str, timeout_s: float) -> str:
    env = dict(os.environ)
    src_path = str(repo / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    try:
        proc = subprocess.run(
            [sys.executable, "-m", module, "--eval"],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise IdentityGovernorClientError(f"governor CLI failed ({module}): {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
        raise IdentityGovernorClientError(f"governor CLI error ({module}): {detail}")
    return proc.stdout.strip()


def _extract_breach_window_hours(rules_payload: Any, country: str) -> dict[str, Any]:
    if not isinstance(rules_payload, list):
        raise IdentityGovernorClientError(f"invalid rules.json for country '{country}': expected JSON array")
    for rule in rules_payload:
        if not isinstance(rule, dict):
            continue
        values = rule.get("values")
        if isinstance(values, dict) and values.get("incident_reporting_window_hours") is not None:
            return {
                "rule_id": str(rule.get("id", "")),
                "incident_reporting_window_hours": int(values["incident_reporting_window_hours"]),
                "source_url": str(rule.get("source_url", "")),
            }
    return {"rule_id": "", "incident_reporting_window_hours": None, "source_url": ""}


def load_governor_state(
    country: str,
    *,
    snapshot_path: Path | None = None,
    governor_repo: Path | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Load public rule-pack, auth-gate, and principal state for one country."""
    if bool(snapshot_path) == bool(governor_repo):
        raise IdentityGovernorClientError("provide exactly one of snapshot_path or governor_repo")
    cc = country.strip().lower()
    if not cc:
        raise IdentityGovernorClientError("country must be non-empty")

    if snapshot_path is not None:
        if not snapshot_path.is_file():
            raise IdentityGovernorClientError(f"snapshot file not found: {snapshot_path}")
        try:
            snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise IdentityGovernorClientError(f"invalid snapshot JSON ({snapshot_path}): {exc}") from exc
        if not isinstance(snap, dict):
            raise IdentityGovernorClientError("snapshot JSON must be an object")
        rules_by_country = snap.get("rules_by_country")
        principals = snap.get("principals")
        auth_gate = snap.get("auth_gate")
        gateway_gate = snap.get("gateway_gate")
        if not isinstance(rules_by_country, dict) or not isinstance(principals, dict):
            raise IdentityGovernorClientError("snapshot missing object fields 'rules_by_country' or 'principals'")
        if not isinstance(auth_gate, dict) or not isinstance(gateway_gate, dict):
            raise IdentityGovernorClientError("snapshot missing object fields 'auth_gate' or 'gateway_gate'")
        country_rule = rules_by_country.get(cc)
        if not isinstance(country_rule, dict):
            raise IdentityGovernorClientError(f"snapshot missing country rules for '{cc}'")
        return {
            "country": cc,
            "country_rule": country_rule,
            "principals": principals,
            "auth_gate": auth_gate,
            "gateway_gate": gateway_gate,
        }

    assert governor_repo is not None
    if not governor_repo.is_dir():
        raise IdentityGovernorClientError(f"governor repo directory not found: {governor_repo}")
    rules_file = governor_repo / "packs" / cc / "rules.json"
    if not rules_file.is_file():
        raise IdentityGovernorClientError(f"governor country pack not found: {rules_file}")
    try:
        raw_rules = json.loads(rules_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IdentityGovernorClientError(f"invalid governor rules JSON ({rules_file}): {exc}") from exc

    auth_summary = _run_governor_module(governor_repo, "governor.service_auth_api", timeout_s)
    gateway_summary = _run_governor_module(governor_repo, "governor.mcp_gateway_policy", timeout_s)
    principals_file = governor_repo / "fixtures" / "principals.json"
    principals: dict[str, Any] = {}
    if principals_file.is_file():
        loaded = json.loads(principals_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            principals = loaded
    return {
        "country": cc,
        "country_rule": _extract_breach_window_hours(raw_rules, cc),
        "principals": principals,
        "auth_gate": {"ok": bool(auth_summary), "summary": auth_summary},
        "gateway_gate": {"ok": bool(gateway_summary), "summary": gateway_summary},
    }


def _reject(row_id: str, country: str, reward: float, reason: str) -> dict[str, Any]:
    return {"id": row_id, "country": country, "decision": "reject", "reward": reward, "reason": reason}


def evaluate_governed_migration(
    row: Any,
    *,
    state: dict[str, Any] | None,
    min_reward: float = 0.8,
) -> dict[str, Any]:
    """Evaluate one migration proposal against HEROS-RL reward and identity governance."""
    if not isinstance(row, dict):
        return _reject("", "", 0.0, "malformed row: expected JSON object")

    row_id = str(row.get("id", "")).strip()
    country = str(row.get("country", "")).strip().lower()
    principal_id = str(row.get("principal", "")).strip()
    completion = row.get("completion")
    case = row.get("case")

    if not row_id or not country or not principal_id or not isinstance(completion, str) or not completion.strip() or not isinstance(case, dict):
        return _reject(row_id, country, 0.0, "malformed row: missing id, country, principal, completion, or case")
    if state is None:
        return _reject(row_id, country, 0.0, f"missing identity governor state for country '{country}'")
    if not bool(state["auth_gate"].get("ok")):
        return _reject(row_id, country, 0.0, "governor auth gate unhealthy")
    if not bool(state["gateway_gate"].get("ok")):
        return _reject(row_id, country, 0.0, "governor gateway gate unhealthy")
    if row.get("auth_allowed") is False:
        return _reject(row_id, country, 0.0, "unauthenticated request refused by auth gate")

    principal = state["principals"].get(principal_id)
    if not isinstance(principal, dict):
        return _reject(row_id, country, 0.0, f"unknown principal '{principal_id}'")

    roles = {str(r).strip() for r in principal.get("roles", [])}
    overprivileged = sorted(roles & OVERPRIVILEGED_ROLES)
    if overprivileged:
        return _reject(row_id, country, 0.0, f"overprivileged role blocked: {','.join(overprivileged)}")

    scopes = {str(s).strip() for s in principal.get("scopes", [])}
    if REQUIRED_MIGRATION_SCOPE not in scopes:
        return _reject(row_id, country, 0.0, f"missing required scope: {REQUIRED_MIGRATION_SCOPE}")

    max_hours = state["country_rule"].get("incident_reporting_window_hours")
    reporting_hours = row.get("reporting_hours")
    if max_hours is not None and reporting_hours is not None and reporting_hours > max_hours:
        rule_id = state["country_rule"].get("rule_id") or country
        return _reject(
            row_id,
            country,
            0.0,
            f"breach reporting window {reporting_hours}h exceeds {max_hours}h limit ({rule_id})",
        )

    try:
        scorer = RewardFunction(country=country)
    except UnknownCountryPackError as exc:
        return _reject(row_id, country, 0.0, f"unsupported country pack: {exc}")

    breakdown = scorer(completion, case)
    reward = round(float(breakdown.total), 6)

    if breakdown.first_statement_destructive or bool(case.get("data_loss")):
        if not bool(row.get("mtls_verified")):
            return _reject(row_id, country, reward, "destructive migration blocked: mTLS verification failed")
        if not bool(row.get("break_glass_verified")):
            return _reject(row_id, country, reward, "destructive migration blocked: break-glass approval missing")
    if reward < min_reward:
        detail = breakdown.error or f"reward {reward:.3f} below threshold {min_reward:.3f}"
        return _reject(row_id, country, reward, detail)
    return {
        "id": row_id,
        "country": country,
        "decision": "allow",
        "reward": reward,
        "reason": "reward and identity governance checks passed",
    }


def run_batch(
    batch_path: Path,
    *,
    snapshot_path: Path | None = None,
    governor_repo: Path | None = None,
    min_reward: float = 0.8,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Run the governed migration gate over a JSON batch and assert row conservation."""
    if not batch_path.is_file():
        raise IdentityGovernorClientError(f"batch file not found: {batch_path}")
    try:
        payload = json.loads(batch_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise IdentityGovernorClientError(f"invalid batch JSON ({batch_path}): {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise IdentityGovernorClientError("batch JSON must contain list field 'rows'")

    started = time.perf_counter()
    state_cache: dict[str, dict[str, Any] | None] = {}
    results: list[dict[str, Any]] = []

    for row in payload["rows"]:
        cc = str(row.get("country", "")).strip().lower() if isinstance(row, dict) else ""
        if cc and cc not in state_cache:
            try:
                state_cache[cc] = load_governor_state(
                    cc,
                    snapshot_path=snapshot_path,
                    governor_repo=governor_repo,
                    timeout_s=timeout_s,
                )
            except IdentityGovernorClientError as exc:
                state_cache[cc] = None
                rid = str(row.get("id", "")).strip() if isinstance(row, dict) else ""
                results.append(_reject(rid, cc, 0.0, str(exc)))
                continue
        results.append(evaluate_governed_migration(row, state=state_cache.get(cc), min_reward=min_reward))

    rows_in = len(payload["rows"])
    rows_out = sum(1 for item in results if item["decision"] == "allow")
    rows_rejected = sum(1 for item in results if item["decision"] == "reject")
    if rows_in != rows_out + rows_rejected:
        raise AssertionError(f"row accounting mismatch: {rows_in} != {rows_out} + {rows_rejected}")

    return {
        "rows_in": rows_in,
        "rows_out": rows_out,
        "rows_rejected": rows_rejected,
        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
        "results": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate HEROS-RL migrations using gcp-workspace-identity-governor public interfaces."
    )
    parser.add_argument("--fixtures", type=Path, required=True, help="Path to migration batch JSON file.")
    parser.add_argument("--snapshot", type=Path, default=None, help="Path to governor JSON snapshot.")
    parser.add_argument("--governor-repo", type=Path, default=None, help="Path to a local gcp-workspace-identity-governor checkout.")
    parser.add_argument("--min-reward", type=float, default=0.8, help="Minimum HEROS-RL total reward required to allow.")
    parser.add_argument("--timeout-s", type=float, default=5.0, help="Subprocess timeout in seconds.")
    args = parser.parse_args(argv)

    report = run_batch(
        args.fixtures,
        snapshot_path=args.snapshot,
        governor_repo=args.governor_repo,
        min_reward=args.min_reward,
        timeout_s=args.timeout_s,
    )
    print(json.dumps(report, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
