#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Thin approval-gated CLI wrapper around heros_rl.verify_repair."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from heros_rl.verify_repair import repair_migration_output  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dry-run or approval-gated repair wrapper for HEROS-RL payloads.")
    parser.add_argument("--input", type=Path, required=True, help="Path to input JSON payload")
    parser.add_argument("--write", type=Path, default=None, help="Optional output path (requires --approve)")
    parser.add_argument("--approve", action="store_true", help="Explicit human approval flag required before writing files")
    args = parser.parse_args(argv)

    if args.write is not None and not args.approve:
        print("Error: Human approval required before writing files (re-run with --approve).", file=sys.stderr)
        return 2

    if not args.input.is_file():
        print(f"Error: Input file not found: {args.input}", file=sys.stderr)
        return 1

    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"Error: Malformed JSON input: {exc}", file=sys.stderr)
        return 1

    if not isinstance(payload, dict) or not payload:
        print("Error: Empty or non-object JSON payload", file=sys.stderr)
        return 1

    result = repair_migration_output(payload)
    out_obj = {
        "dry_run": args.write is None,
        "passed": result.passed,
        "initial_score": result.initial_score,
        "final_score": result.final_score,
        "rounds_executed": result.rounds_executed,
        "human_review_required": result.human_review_required,
    }
    if args.write is not None:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(out_obj, indent=2))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
