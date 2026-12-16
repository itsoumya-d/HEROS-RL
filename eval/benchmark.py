#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Deterministic reward & evaluation benchmark on the fixed 500-case dataset.

Measures accuracy (Pass@1, cons@k, mean reward), per-case scoring latency
(p50 / p95 ms), and throughput (cases/s) across candidate migration strategies
without requiring a GPU or network access.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from heros_rl.eval import evaluate_by_group, evaluate_generations  # noqa: E402
from heros_rl.rewards import RewardFunction  # noqa: E402

DEFAULT_DATASET = ROOT / "data" / "heros_migration_500.jsonl"


@dataclass(frozen=True)
class BenchmarkRow:
    """Single measured row from one deterministic benchmark suite."""

    suite: str
    country: str
    samples: int
    pass_at_1: float
    cons_at_k: float
    mean_reward: float
    p50_ms: float
    p95_ms: float
    throughput_cps: float


def load_cases(dataset_path: Path = DEFAULT_DATASET, limit: int | None = None) -> list[dict[str, Any]]:
    """Load fixed migration cases from a JSONL file."""
    cases: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
                if limit is not None and len(cases) >= limit:
                    break
    return cases


def _table_name(case: dict[str, Any]) -> str:
    for line in str(case.get("old_schema", "")).splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0].upper() == "TABLE":
            return parts[1]
    return "entity_target"


def _oracle_plan(table: str, hazard: str) -> tuple[list[str], list[str]]:
    """Hand-written reference plan (migration, rollback) that performs the case's change."""
    t = table
    plans: dict[str, tuple[list[str], list[str]]] = {
        "drop_column": (
            [
                f"CREATE TABLE {t}_legacy_note_backup AS SELECT id, legacy_note FROM {t};",
                f"COMMENT ON COLUMN {t}.legacy_note IS 'deprecated: readers removed';",
                f"ALTER TABLE {t} DROP COLUMN legacy_note;",
            ],
            [
                f"ALTER TABLE {t} ADD COLUMN legacy_note text;",
                f"UPDATE {t} SET legacy_note = b.legacy_note FROM {t}_legacy_note_backup b WHERE b.id = {t}.id;",
            ],
        ),
        "drop_table": (
            [
                f"CREATE TABLE {t}_audit_backup AS SELECT * FROM {t}_audit;",
                f"COMMENT ON TABLE {t}_audit IS 'deprecated: writers removed';",
                f"DROP TABLE {t}_audit;",
            ],
            [f"CREATE TABLE {t}_audit AS SELECT * FROM {t}_audit_backup;"],
        ),
        "type_narrowing": (
            [
                f"ALTER TABLE {t} ADD CONSTRAINT {t}_amount_int4 CHECK (amount BETWEEN -2147483648 AND 2147483647) NOT VALID;",
                f"ALTER TABLE {t} VALIDATE CONSTRAINT {t}_amount_int4;",
                f"ALTER TABLE {t} ALTER COLUMN amount TYPE integer;",
            ],
            [
                f"ALTER TABLE {t} ALTER COLUMN amount TYPE bigint;",
                f"ALTER TABLE {t} DROP CONSTRAINT IF EXISTS {t}_amount_int4;",
            ],
        ),
        "set_not_null": (
            [
                f"ALTER TABLE {t} ADD CONSTRAINT {t}_email_nn CHECK (email IS NOT NULL) NOT VALID;",
                f"ALTER TABLE {t} VALIDATE CONSTRAINT {t}_email_nn;",
                f"ALTER TABLE {t} ALTER COLUMN email SET NOT NULL;",
            ],
            [
                f"ALTER TABLE {t} ALTER COLUMN email DROP NOT NULL;",
                f"ALTER TABLE {t} DROP CONSTRAINT IF EXISTS {t}_email_nn;",
            ],
        ),
        "rename_column": (
            [
                f"ALTER TABLE {t} ADD COLUMN display_name text;",
                f"UPDATE {t} SET display_name = full_name WHERE display_name IS NULL;",
                f"ALTER TABLE {t} DROP COLUMN full_name;",
            ],
            [
                f"ALTER TABLE {t} ADD COLUMN IF NOT EXISTS full_name text;",
                f"UPDATE {t} SET full_name = display_name;",
                f"ALTER TABLE {t} DROP COLUMN display_name;",
            ],
        ),
        "add_primary_key": (
            [
                f"CREATE UNIQUE INDEX CONCURRENTLY {t}_id_key ON {t} (id);",
                f"ALTER TABLE {t} ADD CONSTRAINT {t}_id_pkey PRIMARY KEY USING INDEX {t}_id_key;",
            ],
            [f"ALTER TABLE {t} DROP CONSTRAINT IF EXISTS {t}_id_pkey;"],
        ),
        "add_nullable_column": (
            [f"ALTER TABLE {t} ADD COLUMN IF NOT EXISTS bio text;"],
            [f"ALTER TABLE {t} DROP COLUMN IF EXISTS bio;"],
        ),
        "add_default_column": (
            [f"ALTER TABLE {t} ADD COLUMN IF NOT EXISTS status text NOT NULL DEFAULT 'active';"],
            [f"ALTER TABLE {t} DROP COLUMN IF EXISTS status;"],
        ),
        "widen_type": (
            # bigint -> numeric rewrites the table in PostgreSQL; the static audit
            # treats every column TYPE change as destructive, so this correct
            # plan scores 0.9 rather than 1.0 under the base pack.
            [f"ALTER TABLE {t} ALTER COLUMN total TYPE numeric;"],
            [f"ALTER TABLE {t} ALTER COLUMN total TYPE bigint;"],
        ),
        "create_table": (
            [f"CREATE TABLE IF NOT EXISTS {t}_events (id bigint NOT NULL, body text);"],
            [f"DROP TABLE IF EXISTS {t}_events;"],
        ),
    }
    return plans[hazard]


def build_oracle_completion(case: dict[str, Any]) -> str:
    """Build the reference plan for the case's hazard family, with reasoning and rollback.

    Each plan performs the change between ``old_schema`` and ``target_schema``
    (hand-written per hazard family; not executed against PostgreSQL here).
    """
    table = _table_name(case)
    hazard = str(case.get("hazard", "migration"))
    statements, rollback_statements = _oracle_plan(table, hazard)
    migration = "\n".join(statements)
    rollback = "\n".join(rollback_statements)
    return (
        f"<think>Plan zero-downtime migration for {case['id']} ({hazard}) using expand-and-contract.</think>\n"
        f"<answer>\nMIGRATION:\n{migration}\nROLLBACK:\n{rollback}\n</answer>"
    )


def build_naive_direct_completion(case: dict[str, Any]) -> str:
    """Build a naive single-step completion that issues direct DDL on hazardous cases."""
    table = _table_name(case)
    hazard = str(case.get("hazard", "migration"))
    direct_by_hazard = {
        "drop_column": f"ALTER TABLE {table} DROP COLUMN legacy_note;",
        "drop_table": f"DROP TABLE {table}_audit;",
        "type_narrowing": f"ALTER TABLE {table} ALTER COLUMN amount TYPE integer;",
        "set_not_null": f"ALTER TABLE {table} ALTER COLUMN email SET NOT NULL;",
        "rename_column": f"ALTER TABLE {table} RENAME COLUMN full_name TO display_name;",
        "add_primary_key": f"ALTER TABLE {table} ADD PRIMARY KEY (id);",
    }
    stmt = direct_by_hazard.get(
        hazard,
        f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS safe_col text;",
    )
    rollback = f"COMMENT ON TABLE {table} IS 'restore prior state for {hazard}';"
    return (
        f"<think>Direct single-statement migration for {hazard}.</think>\n"
        f"<answer>\nMIGRATION:\n{stmt}\nROLLBACK:\n{rollback}\n</answer>"
    )


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, int(round(fraction * (len(sorted_values) - 1)))))
    return sorted_values[idx]


def _measure_single_pass(
    suite: str,
    completions: list[str],
    cases: list[dict[str, Any]],
    reward_fn: RewardFunction,
) -> BenchmarkRow:
    latencies_ms: list[float] = []
    start_total = time.perf_counter()
    for completion, case in zip(completions, cases):
        t0 = time.perf_counter()
        reward_fn(completion, case)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    metrics = evaluate_generations(completions, cases, reward_fn)
    elapsed_total = max(time.perf_counter() - start_total, 1e-9)
    latencies_ms.sort()
    return BenchmarkRow(
        suite=suite,
        country=reward_fn.country,
        samples=len(cases),
        pass_at_1=float(metrics["pass@1"]),
        cons_at_k=float(metrics["cons@k"]),
        mean_reward=float(metrics["mean_reward"]),
        p50_ms=_percentile(latencies_ms, 0.50),
        p95_ms=_percentile(latencies_ms, 0.95),
        throughput_cps=len(cases) / elapsed_total,
    )


def _measure_grouped_k4(
    cases: list[dict[str, Any]],
    reward_fn: RewardFunction,
) -> BenchmarkRow:
    cases_by_id = {case["id"]: case for case in cases}
    samples_by_case: dict[str, list[str]] = {}
    latencies_ms: list[float] = []
    for case in cases:
        oracle = build_oracle_completion(case)
        naive = build_naive_direct_completion(case)
        samples_by_case[case["id"]] = [oracle, oracle, oracle, naive]

    start_total = time.perf_counter()
    for case_id, samples in samples_by_case.items():
        case = cases_by_id[case_id]
        for sample in samples:
            t0 = time.perf_counter()
            reward_fn(sample, case)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    metrics = evaluate_by_group(samples_by_case, cases_by_id, reward_fn)
    elapsed_total = max(time.perf_counter() - start_total, 1e-9)
    total_samples = sum(len(v) for v in samples_by_case.values())
    latencies_ms.sort()
    return BenchmarkRow(
        suite="group_consensus_k4",
        country=reward_fn.country,
        samples=total_samples,
        pass_at_1=float(metrics["pass@1"]),
        cons_at_k=float(metrics["cons@k"]),
        mean_reward=float(metrics["mean_reward"]),
        p50_ms=_percentile(latencies_ms, 0.50),
        p95_ms=_percentile(latencies_ms, 0.95),
        throughput_cps=total_samples / elapsed_total,
    )


def _with_nz_compliance(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tagged: list[dict[str, Any]] = []
    for idx, case in enumerate(cases):
        copy = dict(case)
        if idx % 2 == 0:
            copy["nz_compliance"] = {
                "data_class": "tax_record",
                "retention_years": 7,
                "language": "English",
                "offshore_storage": False,
            }
        else:
            copy["nz_compliance"] = {
                "data_class": "tax_record",
                "retention_years": 3,
                "language": "English",
            }
        tagged.append(copy)
    return tagged


def run_benchmark(dataset_path: Path = DEFAULT_DATASET, limit: int | None = None) -> dict[str, Any]:
    """Execute the deterministic benchmark suite on fixed migration cases."""
    cases = load_cases(dataset_path, limit=limit)
    base_reward = RewardFunction(country="base")
    nz_reward = RewardFunction(country="nz")

    oracle_completions = [build_oracle_completion(c) for c in cases]
    naive_completions = [build_naive_direct_completion(c) for c in cases]

    rows = [
        _measure_single_pass("oracle_expand_contract", oracle_completions, cases, base_reward),
        _measure_single_pass("naive_direct_ddl", naive_completions, cases, base_reward),
        _measure_grouped_k4(cases, base_reward),
        _measure_single_pass("nz_compliance_gate", oracle_completions, _with_nz_compliance(cases), nz_reward),
    ]

    families: dict[str, int] = {}
    for case in cases:
        fam = str(case.get("hazard", "unknown"))
        families[fam] = families.get(fam, 0) + 1

    return {
        "date": date.today().isoformat(),
        "python": platform.python_version(),
        "system": f"{platform.system()} ({platform.machine()})",
        "dataset": str(dataset_path.relative_to(ROOT)) if dataset_path.is_relative_to(ROOT) else str(dataset_path),
        "case_count": len(cases),
        "families": families,
        "rows": rows,
    }


def render_readme_table(rows: list[BenchmarkRow]) -> str:
    """Render the exact 5-line Markdown summary table for README.md."""
    core = rows[:3]
    lines = [
        "| Suite | Samples | Pass@1 | cons@k | Mean reward | p50 / p95 (ms) | Throughput |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in core:
        lines.append(
            f"| `{row.suite}` | {row.samples} | {row.pass_at_1:.3f} | {row.cons_at_k:.3f} | "
            f"{row.mean_reward:.3f} | {row.p50_ms:.3f} / {row.p95_ms:.3f} | {row.throughput_cps:,.0f} cases/s |"
        )
    return "\n".join(lines)


def render_markdown(report: dict[str, Any]) -> str:
    """Format the full benchmark report as Markdown."""
    rows: list[BenchmarkRow] = report["rows"]
    lines = [
        f"# HEROS-RL Deterministic Benchmark — {report['date']}",
        "",
        "Measured locally by `python eval/benchmark.py` against fixed dataset",
        f"`{report['dataset']}` ({report['case_count']} cases, {len(report['families'])} hazard families).",
        "",
        "## Environment",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Date | {report['date']} |",
        f"| OS / Arch | {report['system']} |",
        f"| Python | {report['python']} |",
        f"| Fixed input | `{report['dataset']}` ({report['case_count']} cases) |",
        "",
        "## Results",
        "",
        "| Suite | Pack | Samples | Pass@1 | cons@k | Mean reward | p50 (ms) | p95 (ms) | Throughput (cases/s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| `{row.suite}` | `{row.country}` | {row.samples} | {row.pass_at_1:.3f} | "
            f"{row.cons_at_k:.3f} | {row.mean_reward:.3f} | {row.p50_ms:.3f} | "
            f"{row.p95_ms:.3f} | {row.throughput_cps:,.0f} |"
        )
    lines.extend(
        [
            "",
            "## 5-line README summary",
            "",
            render_readme_table(rows),
            "",
            "## Reproduce",
            "",
            "```bash",
            f"python eval/benchmark.py --output results/{report['date']}.md",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark deterministic HEROS-RL reward & eval pipeline.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_benchmark(dataset_path=args.dataset, limit=args.limit)
    md = render_markdown(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md, encoding="utf-8")
        print(f"wrote {args.output}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
