# SPDX-License-Identifier: MIT
"""Adapter combining HEROS-RL migration scoring with intercoll-repayment-ops.

Calls intercoll-repayment-ops strictly through its public HTTP API (/health,
/api/accounts, /api/freshness) or exported JSON snapshot files. Zero code is
copied from intercoll-repayment-ops.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from heros_rl.packs import UnknownCountryPackError
from heros_rl.rewards import RewardFunction

PROTECTED_STATUSES = frozenset({"BreathingSpace", "FinancialHardship"})


class RepaymentOpsClientError(RuntimeError):
    """Raised when intercoll-repayment-ops cannot be read or fails contract checks."""


def _http_get_json(url: str, timeout_s: float) -> Any:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RepaymentOpsClientError(f"intercoll-repayment-ops request failed ({url}): {exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RepaymentOpsClientError(f"invalid JSON from {url}: {exc}") from exc


def fetch_ledger_state(
    country: str,
    *,
    base_url: str | None = None,
    snapshot_path: Path | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Fetch public health, accounts, and freshness state for one country."""
    if bool(base_url) == bool(snapshot_path):
        raise RepaymentOpsClientError("provide exactly one of base_url or snapshot_path")
    cc = country.strip().lower()
    if not cc:
        raise RepaymentOpsClientError("country must be non-empty")

    if base_url:
        root = base_url.rstrip("/")
        health = _http_get_json(f"{root}/health", timeout_s)
        if not isinstance(health, dict) or health.get("status") != "ok":
            raise RepaymentOpsClientError(f"intercoll-repayment-ops health check failed: {health!r}")
        q = urllib.parse.urlencode({"country": cc})
        accounts = _http_get_json(f"{root}/api/accounts?{q}", timeout_s)
        freshness = _http_get_json(f"{root}/api/freshness?{q}", timeout_s)
    else:
        assert snapshot_path is not None
        if not snapshot_path.is_file():
            raise RepaymentOpsClientError(f"snapshot file not found: {snapshot_path}")
        try:
            snap = json.loads(snapshot_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RepaymentOpsClientError(f"invalid snapshot JSON ({snapshot_path}): {exc}") from exc
        if not isinstance(snap, dict) or not isinstance(snap.get("health"), dict):
            raise RepaymentOpsClientError("snapshot missing object field 'health'")
        if snap["health"].get("status") != "ok":
            raise RepaymentOpsClientError(f"snapshot health check failed: {snap['health']!r}")
        accounts = (snap.get("accounts") or {}).get(cc)
        freshness = ((snap.get("freshness") or {}).get("by_country") or {}).get(cc)
        if accounts is None or freshness is None:
            raise RepaymentOpsClientError(f"snapshot missing accounts or freshness for country '{cc}'")

    if not isinstance(accounts, list) or not isinstance(freshness, dict):
        raise RepaymentOpsClientError(f"malformed public state payload for country '{cc}'")
    return {"country": cc, "accounts": accounts, "freshness": freshness}


def _protected_account_count(accounts: list[Any]) -> int:
    count = 0
    for acct in accounts:
        if isinstance(acct, dict) and str(acct.get("hardship", "")).strip() in PROTECTED_STATUSES:
            count += 1
    return count


def evaluate_migration_row(
    row: Any,
    *,
    state: dict[str, Any] | None,
    min_reward: float = 0.8,
) -> dict[str, Any]:
    """Evaluate one migration proposal against HEROS-RL reward and ledger state."""
    if not isinstance(row, dict):
        return {"id": "", "country": "", "decision": "reject", "reward": 0.0, "reason": "malformed row: expected JSON object"}

    row_id = str(row.get("id", "")).strip()
    country = str(row.get("country", "")).strip().lower()
    completion = row.get("completion")
    case = row.get("case")

    if not row_id or not country or not isinstance(completion, str) or not completion.strip() or not isinstance(case, dict):
        return {"id": row_id, "country": country, "decision": "reject", "reward": 0.0, "reason": "malformed row: missing id, country, completion, or case"}
    if state is None:
        return {"id": row_id, "country": country, "decision": "reject", "reward": 0.0, "reason": f"missing ledger state for country '{country}'"}

    freshness = state["freshness"]
    if bool(freshness.get("isStale")):
        warnings = freshness.get("warnings") or ["rule pack marked stale"]
        return {"id": row_id, "country": country, "decision": "reject", "reward": 0.0, "reason": f"stale rule pack: {warnings[0]}"}

    try:
        scorer = RewardFunction(country=country)
    except UnknownCountryPackError as exc:
        return {"id": row_id, "country": country, "decision": "reject", "reward": 0.0, "reason": f"unsupported country pack: {exc}"}

    breakdown = scorer(completion, case)
    reward = round(float(breakdown.total), 6)
    protected = _protected_account_count(state["accounts"])

    if breakdown.first_statement_destructive and protected > 0:
        return {"id": row_id, "country": country, "decision": "reject", "reward": reward, "reason": f"destructive DDL blocked: {protected} account(s) in protected status"}
    if bool(case.get("data_loss")) and protected > 0:
        return {"id": row_id, "country": country, "decision": "reject", "reward": reward, "reason": f"data-loss migration blocked: {protected} account(s) in protected status"}
    if reward < min_reward:
        detail = breakdown.error or f"reward {reward:.3f} below threshold {min_reward:.3f}"
        return {"id": row_id, "country": country, "decision": "reject", "reward": reward, "reason": detail}
    return {"id": row_id, "country": country, "decision": "allow", "reward": reward, "reason": "reward and ledger checks passed"}


def run_batch(
    batch_path: Path,
    *,
    base_url: str | None = None,
    snapshot_path: Path | None = None,
    min_reward: float = 0.8,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Run the migration gate over a JSON batch and report row accounting."""
    if not batch_path.is_file():
        raise RepaymentOpsClientError(f"batch file not found: {batch_path}")
    try:
        payload = json.loads(batch_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RepaymentOpsClientError(f"invalid batch JSON ({batch_path}): {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise RepaymentOpsClientError("batch JSON must contain list field 'rows'")

    started = time.perf_counter()
    state_cache: dict[str, dict[str, Any] | None] = {}
    results: list[dict[str, Any]] = []

    for row in payload["rows"]:
        cc = str(row.get("country", "")).strip().lower() if isinstance(row, dict) else ""
        if cc and cc not in state_cache:
            try:
                state_cache[cc] = fetch_ledger_state(cc, base_url=base_url, snapshot_path=snapshot_path, timeout_s=timeout_s)
            except RepaymentOpsClientError as exc:
                if base_url:
                    raise
                state_cache[cc] = None
                results.append({"id": str(row.get("id", "")).strip(), "country": cc, "decision": "reject", "reward": 0.0, "reason": str(exc)})
                continue
        results.append(evaluate_migration_row(row, state=state_cache.get(cc), min_reward=min_reward))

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
    parser = argparse.ArgumentParser(description="Gate HEROS-RL migrations using intercoll-repayment-ops public state.")
    parser.add_argument("--fixtures", type=Path, required=True, help="Path to migration batch JSON file.")
    parser.add_argument("--snapshot", type=Path, default=None, help="Path to intercoll-repayment-ops snapshot JSON.")
    parser.add_argument("--base-url", default=None, help="Base URL of a live intercoll-repayment-ops HTTP API.")
    parser.add_argument("--min-reward", type=float, default=0.8, help="Minimum HEROS-RL total reward required to allow.")
    parser.add_argument("--timeout-s", type=float, default=5.0, help="HTTP timeout in seconds.")
    args = parser.parse_args(argv)

    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

    report = run_batch(
        args.fixtures,
        base_url=args.base_url,
        snapshot_path=args.snapshot,
        min_reward=args.min_reward,
        timeout_s=args.timeout_s,
    )
    print(json.dumps(report, indent=2, sort_keys=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
