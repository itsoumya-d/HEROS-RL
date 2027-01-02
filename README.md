# HEROS-RL

Critic-free **Group Relative Policy Optimization (GRPO)** for rewriting
hazardous PostgreSQL schema migrations into zero-downtime expand-and-contract
plans — deterministic verifier, 500-case dataset, evaluation harness, and
TRL/Unsloth training entry points for `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`.

## Verified status & numbers (`main` CI run `52504545724`)

- **Deterministic verifier & reward stack:** zero third-party runtime dependencies; enforces strict format, expand-and-contract SQL safety, and rollback audits.
- **Benchmark dataset:** **`500`** committed migration cases (`python scripts/build_dataset.py --check`).
- **Automated tests:** **`199` core unit tests passing** (`6.654s` local, `OK (skipped=5)` without PyTorch) plus **`5` CPU PyTorch GRPO loss tests passing** in GitHub Actions (`CI` `52504545724`).
- **Model training:** TRL/Unsloth 1.5B scripts are provided; empirical GPU run results are pending (see [RESULTS.md](RESULTS.md)).

## Run locally

```bash
python3 -m pip install -e .
python3 scripts/build_dataset.py --check
python3 -m unittest discover -s tests -q
```

HEROS-RL replaces the PPO value network with a group baseline: sample `G`
completions per migration prompt, normalise their deterministic rewards inside
the group, and optimise the clipped surrogate with an explicit KL penalty to a
frozen reference policy.

## Research basis

- DeepSeekMath — GRPO (arXiv:2402.03300)
- DeepSeek-R1 — rule-based format/accuracy rewards (arXiv:2501.12948)
- Demystifying GRPO — group-relative advantage as a U-statistic (arXiv:2603.01162)
- Reflexion — verbal self-correction protocol reused by the reward diagnostics
  (arXiv:2303.11366)

## What is implemented

| Component | Status |
|---|---|
| Group-relative advantage `A_i = (r_i - mean(r)) / (std(r) + eps)` | Implemented, unit tested |
| Clipped GRPO surrogate + k3 KL penalty | Implemented in PyTorch, unit tested |
| Strict ` thinking/<answer>` format reward | Implemented |
| SQL safety audit (expand/contract and rollback) | Implemented, unit tested |
| Optional forge-binary risk analysis | Implemented (`HEROS_FORGE_BIN`) |
| 500-case deterministic dataset | Generated and committed |
| Pass@1 / cons@k evaluation | Implemented |
| TRL + Unsloth 1.5B training scripts | Provided (GPU required) |
| 1.5B empirical results | Not run in this environment; see [RESULTS.md](RESULTS.md) |

## Install

```bash
python -m pip install -e .
# GPU training:
python -m pip install -e ".[train]"
```

No runtime dependency is needed for the reward, dataset, or evaluation logic.

## Quick start

```python
from heros_rl import RewardFunction, group_relative_advantages

advantages = group_relative_advantages([0.0, 0.4, 0.9, 1.0])
reward = RewardFunction()
print(reward(completion, case).to_dict())
```

Build or verify the dataset:

```bash
python scripts/build_dataset.py
python scripts/build_dataset.py --check
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Reward design

Every completion is scored on two deterministic axes:

1. **Format reward** — reasoning must be enclosed in ` thinking...</think>` and
   the executable plan in `<answer>...</answer>`. Both must be non-empty.
2. **Accuracy reward** — the answer must contain `MIGRATION:` and `ROLLBACK:`
   sections. The SQL audit:
   - parses statements outside quotes and comments,
   - rejects unknown statement starts,
   - rejects `DROP`, `TRUNCATE`, `DELETE FROM`, type narrowing,
     `SET NOT NULL`, direct `RENAME`, and direct `PRIMARY KEY` additions as the
     first statement when the case requires expand-and-contract,
   - awards partial credit for a multi-phase plan, a safe first step, and a
     non-empty rollback.

When `HEROS_FORGE_BIN` or `forge` on `PATH` is available, the reward also calls
`forge analyze --from <old> --to <target>` and uses its `risk_tier`,
`has_data_loss`, and `decision_required` fields as a second deterministic
signal. The forge call is optional; the static audit is the reproducible
fallback.

A future PostgreSQL sandbox adapter can execute the migration and rollback in a
transaction. It is intentionally not enabled by default so training rewards stay
deterministic and dependency-free.

## Dataset

`data/heros_migration_500.jsonl` contains 500 prompts across 10 families:

| Family | Cases | Data loss | Expand/contract |
|---|---:|---:|---:|
| drop_column | 50 | yes | yes |
| drop_table | 50 | yes | yes |
| type_narrowing | 50 | yes | yes |
| set_not_null | 50 | no | yes |
| rename_column | 50 | no | yes |
| add_primary_key | 50 | no | yes |
| add_nullable_column | 50 | no | no |
| add_default_column | 50 | no | no |
| widen_type | 50 | no | no |
| create_table | 50 | no | no |

Totals: 150 data-loss cases, 300 requiring expand-and-contract, 150 SAFE, 50
NOTABLE, 200 HIGH, 100 CRITICAL. The generator is deterministic and CI verifies
the committed file byte-for-byte.

A Hugging Face dataset card is in `data/dataset_card.md`. Publishing requires
an authenticated Hugging Face account; it is not performed automatically.

## Four-iteration corpus mining

`heros_rl/mining.py` implements a dependency-free fastText-style loop: hashed
1–2 gram logistic regression, domain-level positive-fraction filtering
(`> 10%`), URL path-pattern review, seed expansion, and four iterations.

```bash
python scripts/mine_corpus.py
```

The committed fixture (`experiments/mining_results.json`) is synthetic, not a
web crawl. It discovers `docs.example.com` (4/8 positive) and
`proofs.example.org` (3/8 positive), extracts `/docs/migrations/:id` and
`/proofs/:id`, and grows the seed set from 4 to 11 documents. This is the
official fastText library's *loop*, not the official fastText implementation.

## Training

The default model is `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`.

### TRL (Kaggle/Colab T4)

```bash
python scripts/train_grpo_trl.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --group-size 8 \
  --epochs 1 \
  --output outputs/grpo-g8
```

### Unsloth (single GPU, 4-bit)

```bash
python scripts/train_grpo_unsloth.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --group-size 8 \
  --output outputs/grpo-unsloth-g8
```

Both scripts use LoRA and TRL's `GRPOTrainer`. The reward callbacks are in
`heros_rl/trl_rewards.py`; no critic model is instantiated.

Group-size ablation: run with `--group-size 4`, `8`, `16`, and `32` and keep
the evaluation JSON for each run.

## Evaluation

Sample `k` completions per case and compute single-sample Pass@1 plus majority
vote consensus:

```bash
python scripts/evaluate.py \
  --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
  --adapter outputs/grpo-g8 \
  --k 64
```

To score pre-generated completions without a GPU:

```bash
python scripts/score_completions.py --completions samples.jsonl
```

### Deterministic benchmark (`eval/benchmark.py`)

Measured on fixed `data/heros_migration_500.jsonl` (see [results/2026-12-04.md](results/2026-12-04.md)):

| Suite | Samples | Pass@1 | cons@k | Mean reward | p50 / p95 (ms) | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_expand_contract` | 500 | 1.000 | 1.000 | 1.000 | 0.341 / 0.982 | 905 cases/s |
| `naive_direct_ddl` | 500 | 0.400 | 0.400 | 0.700 | 0.215 / 0.546 | 1,387 cases/s |
| `group_consensus_k4` | 2000 | 0.850 | 1.000 | 0.925 | 0.215 / 0.501 | 1,659 cases/s |

## Toy validation

`scripts/toy_grpo.py` trains a 12-parameter contextual bandit with the same GRPO
update. This is an algorithmic check, not an LLM result. With 5 seeds and 300
steps:

| Group size G | Final safe-action accuracy | Final mean reward |
|---:|---:|---:|
| 1 | 0.500 ± 0.000 | 0.338 ± 0.016 |
| 4 | 1.000 ± 0.000 | 0.997 ± 0.004 |
| 8 | 1.000 ± 0.000 | 0.998 ± 0.001 |
| 16 | 1.000 ± 0.000 | 0.999 ± 0.000 |
| 32 | 1.000 ± 0.000 | 0.999 ± 0.001 |

`G = 1` has zero within-group variance, so the advantage is zero and the policy
does not learn — the expected failure mode of a group baseline with no group.
`G >= 4` solves the toy task. Full details are in [RESULTS.md](RESULTS.md).

## Country rules & compliance packs

Rules as of 2026-12-12. Select the country pack explicitly (`RewardFunction(country="nz")`, `RewardFunction(country="sg")`, `RewardFunction(country="gb")`, `RewardFunction(country="de")`, `RewardFunction(country="in")`, or `RewardFunction(country="nl")`; default is `"base"`). Unknown country codes fail loudly with `UnknownCountryPackError`.

| Country | Pack path | Rules covered |
|---|---|---|
| `base` (default) | `packs/base/rules.json` | PostgreSQL expand-and-contract DDL audit & weights |
| `nz` (New Zealand) | `packs/nz/rules.json` | Baseline SQL audit + Privacy Act 2020 (IPP 5, IPP 9, IPP 12) & IRD 7-year record retention / offshore approval |
| `sg` (Singapore) | `packs/sg/rules.json` | Baseline SQL audit + PDPA Breach Notification (3 days / 500 individuals), Retention & Transfer Limitation, & IRAS 5-year record keeping |
| `gb` (United Kingdom) | `packs/gb/rules.json` | Baseline SQL audit + HMRC 6-year limited company record retention / Companies House off-site notice & UK GDPR / ICO 72h breach reporting, Storage Limitation, and International Transfers |
| `de` (Germany) | `packs/de/rules.json` | Baseline SQL audit + AO § 147 (10y/8y/6y retention), AO § 146 (EU vs third-country tax data storage), BDSG § 38 DPO threshold (20 staff / Art. 35 DPIA), & EU GDPR Art. 5 / 33 |
| `in` (India) | `packs/in/rules.json` | Baseline SQL audit + Companies Act Sec 128(5) 8-year books retention, CERT-In 6h reporting & 180-day Indian log retention, DPDP Act Sec 8(7) erasure, and RBI payment data localisation (India-only storage, 24h offshore deletion) |
| `nl` (Netherlands) | `packs/nl/rules.json` | Baseline SQL audit + RVO 7-year / 10-year (immovable property & OSS) business record retention & digital accessibility, GDPR/AVG 72h AP breach notice & internal register, EEA transfer safeguards, processing register (>250 staff or regular/high-risk), and 2-criteria DPIA + AP prior consultation |

Official sources and fetch dates are pinned in `sources.lock.json`.

Verify both baseline and country-pack tests with one command:
- `python -m unittest discover -s tests -p "test_country_pack_sg.py" -v`: `1/8` passing before `packs/sg/rules.json` -> `8/8` passing after.
- `python -m unittest discover -s tests -p "test_country_pack_gb.py" -v`: `1/8` passing before `packs/gb/rules.json` -> `8/8` passing after.
- `python -m unittest discover -s tests -p "test_country_pack_de.py" -v`: `1/6` passing before `packs/de/rules.json` -> `6/6` passing after (`< 0.01s`).
- `python -m unittest discover -s tests -p "test_country_pack_in.py" -v`: `1/8` passing before `packs/in/rules.json` -> `8/8` passing after.
- `python -m unittest discover -s tests -p "test_country_pack_nl.py" -v`: `2/9` passing before `packs/nl/rules.json` -> `9/9` passing after.

```bash
python -m unittest discover -s tests -v
```

### Not covered yet

- Privacy Act 2020 IPPs 1–4, 6–8, 10–11, and IPP 13 unique identifier restrictions
- New Zealand GST taxable supply invoicing breakdowns and PAYE employer deduction calculations
- Custom Inland Revenue language/format exemption workflows beyond statutory `English` / `Māori` defaults
- Singapore PDPA Do Not Call (DNC) registry screening, Consent/Access/Correction obligations, and ACRA Companies Act Section 199 specific winding-up exceptions
- UK GDPR principles (a)–(d), (f) and special category data (Article 9) / DPIA triggers, HMRC late-return / long-life asset record extensions beyond the 6-year baseline, and PAYE/self-employed tax record schedules
- Germany: GoBD procedural documentation audits (BMF administrative circular), BSI IT-Grundschutz C5/SYS database hardening controls, and sectoral KWG/HGB overrides beyond baseline AO §§ 146–147 & BDSG § 38
- India DPDP Act 2023 Section 16 Central Government notified country blacklist restrictions, Section 9 children verifiable-consent age gates, and Income-tax Rule 6F professional books retention schedules
- Netherlands: custom shorter-period retention arrangements with the Belastingdienst, sectoral Dutch Telecommunications Act (`Tw`) retention/cookie provisions, and Autoriteit Persoonsgegevens (AP) sector-specific DPIA mandatory list outside the 9 EU criteria

Not legal or tax advice - check the official source.

## How it stays current

`scripts/watch.py` checks every regulatory URL pinned in `sources.lock.json` (`23` official sources across `nz`, `sg`, `gb`, `de`, `in`, and `nl`) via `.github/workflows/watch.yml` once a day (`06:00 UTC` and manual `workflow_dispatch`). Each run strips HTML markup, hashes the normalized text with SHA-256, records any diff only when a hash changes into `watch/<country>/<YYYY-MM-DD>.json` + `watch/latest.json`, and opens a `Source changed: ...` issue for a human to review—never editing `packs/*/rules.json` automatically. Dead, timed-out, or blocked URLs are logged per source (`FAILED <url>: <err>`) and `scripts/watch.py` exits `0` so temporary upstream outages never turn scheduled runs red. At runtime, `RewardFunction(country=..., timezone=...)` (reading `HEROS_COUNTRY` and `HEROS_TIMEZONE`/`TZ` with system-local default) calls `check_pack_freshness` and emits a `UserWarning` when a pack's `checked_on` date lags a recorded source change.

Measured offline (`python -m unittest discover -s tests -p "test_daily_watch.py" -v`): `0/6` checks before -> `6/6` checks passing in `0.103 s` (unchanged fixture writes nothing; one-line change writes one dated diff; unreachable URL exits `0`).

## Status and limitations

- The 1.5B GRPO training runs are **not** executed in this repository's current
  environment (no CUDA GPU). The scripts and reward stack are ready; the
  empirical 1.5B table will be filled only after GPU runs.
- The static SQL audit is a deterministic proxy for a PostgreSQL sandbox. It
  rejects dangerous first statements but does not prove semantic equivalence.
- The `forge` analysis is optional; without the binary the static audit is used.
- The dataset is synthetic and balanced for training, not a sample of production
  migrations.

## Public-Sector Discovery & Proof-of-Value Readiness Gate

`heros_rl/pov_discovery.py` adds `evaluate_pov_readiness(workload, country=..., catalog_probe=...)` to validate 8 deterministic governance, residency, RBAC, dynamic PII masking, SQL safety, and FinOps credit controls before expanding data platform workloads to production.

Measured locally (`python -m unittest discover -s tests -p "test_pov_discovery.py" -v` and `measure_pov_coverage_benchmark()`): `0/8` -> `8/8` controls checked automatically per workload (`7` unit tests covering normal passes, empty/malformed rejections, `364`/`365`-day and budget boundary thresholds, external catalog probe timeout failures, and order-invariant SHA-256 evidence hashes).

```python
from heros_rl import WorkloadSpec, evaluate_pov_readiness

spec = WorkloadSpec(
    name="public-health-telemetry-pov",
    sql_statements=("CREATE TABLE health_metrics (id BIGINT, region TEXT);",),
    data_classification="restricted",
    residency_region="ap-southeast-1",
    rbac_roles=("PUBLIC_SECTOR_ANALYST",),
    audit_retention_days=365,
    pii_columns=("patient_token",),
    masked_columns=("patient_token",),
    monthly_credit_budget=500.0,
    estimated_monthly_credits=350.0,
)
report = evaluate_pov_readiness(spec, country="sg")
assert report.ready_for_production and report.controls_checked == 8
```

Limits: static rules do not connect to a live cloud warehouse session, and external catalog probes default to offline deterministic checks unless a callable `catalog_probe` is supplied.

## Shop-Floor AI Workflow Planner & Continuous Eval Gate

`heros_rl/shopfloor_agent.py` adds `plan_shopfloor_workflow(spec, model_probe=...)` and `evaluate_shopfloor_suite()` to validate work-instruction signoffs, ERP/MES context keys, pgvector incident similarity scoring, expand-and-contract PostgreSQL DDL safety (`heros_rl.rewards.split_sql`), and per-feature latency/cost budgets before shipping AI workflow updates.

Measured locally (`python -m unittest discover -s tests -p "test_shopfloor_agent.py" -v` and `evaluate_shopfloor_suite()`): `6/12` valid/hazard cases detected correctly with prototype-only checks -> `12/12` cases caught after enabling the 6 production gates (`7` tests passing in `0.002 s`).

```python
from heros_rl import IncidentRecord, ShopfloorFeatureSpec, WorkInstructionStep, plan_shopfloor_workflow

spec = ShopfloorFeatureSpec(
    feature_name="coolant-copilot",
    stack_target="hybrid",
    work_instructions=(WorkInstructionStep("S-1", "Check valve", "Verify 4.2 bar.", True, True),),
    sql_migrations=("ALTER TABLE work_orders ADD COLUMN note TEXT;",),
    incidents=(IncidentRecord("INC-1", "CNC-4", "Blocked valve", (0.9, 0.2, 0.0)),),
    query_embedding=(1.0, 0.2, 0.0),
    erp_context={"plant": "P1", "line_id": "L2", "work_order": "WO-1"},
)
res = plan_shopfloor_workflow(spec)
assert res.production_ready and res.top_incident_id == "INC-1"
```

Limits: vector scoring runs locally over in-memory embeddings without connecting to a live pgvector instance, SAP/MES payloads are checked via caller-supplied context dictionaries, and `model_probe` is offline by default unless supplied.

## Verify-and-Repair Loop (`heros_rl/verify_repair.py`)

`verify_migration_output` scores a migration completion payload (`0`–`100`) against `heros_rl/rubric.json` (passing threshold `80`), while `repair_migration_output` applies deterministic mechanical fixes for up to `3` rounds, writes one JSONL ledger entry per round, and escalates unsafe or incomplete SQL to humans without guessing.

### Rubric (`heros_rl/rubric.json`, threshold `80`)

| Check | Weight | Repairable | What It Checks |
|---|---|---|---|
| `envelope_cleanliness` | 15 | Mechanical | No outer whitespace or wrapping markdown code fences |
| `case_metadata_normalized` | 15 | Mechanical | Trimmed non-empty `case_id` and explicit `country` code |
| `reward_weight_bounds` | 15 | Mechanical | `format_weight` and `accuracy_weight` numeric in `[0.0, 1.0]` |
| `think_and_answer_sections` | 25 | Human review | Non-empty `<think>`, `<answer>`, `MIGRATION:`, and `ROLLBACK:` blocks |
| `safe_migration_audit` | 30 | Human review | `RewardFunction` SQL safety and country-pack compliance pass |

### Before / After Example (`55/100 -> 100/100`)

Measured with `PYTHONPATH=. python3 -c "from heros_rl import run_verify_repair_eval; print(run_verify_repair_eval())"`: `5/10` expected outcomes before repair -> **`10/10`** after (`6/6` tests passing in `0.021 s`; mechanically wrapped payload lifts from **`55/100` to `100/100`**).

```python
from heros_rl import repair_migration_output, verify_migration_output

broken = {
    "case_id": " heros-mig-0001 ", "country": "", "format_weight": 1.45, "accuracy_weight": -0.2,
    "completion": "```xml\n<think>Expand first.</think>\n<answer>\nMIGRATION:\nALTER TABLE t ADD COLUMN c TEXT;\nROLLBACK:\nALTER TABLE t DROP COLUMN IF EXISTS c;\n</answer>\n```",
    "case": {"id": "heros-mig-0001", "hazard": "drop_column", "data_loss": False, "requires_expand_contract": True},
}
print("before:", verify_migration_output(broken).score)  # 55
print("after:", repair_migration_output(broken, ledger_path="/tmp/heros_ledger.jsonl").final_score)  # 100
```

Limits: only mechanical envelope, metadata, and numeric weight faults are repaired automatically; destructive or missing SQL statements stay unmodified and are surfaced in `human_review_required`.

## Deterministic Exploit Variant & CI Regression Gate (`heros_rl/exploit_regression.py`)

`audit_exploit_variants(spec)` and `evaluate_exploit_regression_suite()` gate agent-generated PostgreSQL migrations, webhook configurations, outbound HTTP URLs, and MCP/tool invocations against regression variants covering PostgreSQL Row-Level Security bypasses (`DISABLE ROW LEVEL SECURITY`, `USING (true)`), SQL string interpolation, unverified/replayable webhooks (`verify_hmac`, `constant_time_compare`, `replay_window_seconds`), internal/metadata SSRF hosts, and unallowlisted or shell-escaping agent tool calls.

Measured with `python -m heros_rl.exploit_regression` and `python -m unittest discover -s tests -p "test_exploit_regression.py" -v`:
- Before (SQL format/DDL check only): `4 / 12` exploit & clean regression cases caught
- After (`audit_exploit_variants` enabled): **`12 / 12`** cases caught (`7 / 7` tests passing in `0.187 s`)

```bash
python -m heros_rl.exploit_regression
```

Limits: inspects supplied static SQL, JSON config, URL strings, and structured tool-call dicts deterministically without executing live database queries, DNS resolution (hostnames are checked statically without resolving aliases), or external HTTP requests unless a caller supplies `baseline_probe`.

## Tenant Isolation, Authorization & Chained Audit Gate (`heros_rl/tenant_governance.py`)

Platform engineers running HEROS-RL migration plans can enforce role-based authorization (`viewer`, `developer`, `operator`, `admin`), strict tenant isolation, misuse pattern blocking (`DISABLE ROW LEVEL SECURITY`, `USING (TRUE)`, cross-tenant SQL predicates, `COPY ... TO`, `DROP SCHEMA`), and fail-closed SHA-256 hash-chained JSONL audit logging across every feature request with one call.

Measured with `PYTHONPATH=. python3 -c "from heros_rl import evaluate_governance_suite; print(evaluate_governance_suite())"` and `python -m unittest discover -s tests -p "test_tenant_governance.py" -v`:
- Before (syntax-only `split_sql` check): `3 / 12` governance cases scored accurately
- After (`authorize_and_audit_feature` enabled): **`12 / 12`** cases scored accurately (`7 / 7` tests passing in `0.007 s`, tamper-evident chain verified via `verify_audit_chain`)

```python
from heros_rl import ActorContext, TenantFeatureSpec, authorize_and_audit_feature

actor = ActorContext("eng-1", "acme_sg", ("operator",))
spec = TenantFeatureSpec(
    feature_name="orders-rls",
    operation="execute_migration",
    target_tenant_id="acme_sg",
    sql_statements=("ALTER TABLE orders ENABLE ROW LEVEL SECURITY;",),
)
decision = authorize_and_audit_feature(actor, spec, audit_sink_path="/tmp/heros_audit.jsonl")
assert decision.allowed and decision.audit_hash
```

Limits: inspects supplied SQL statements deterministically via `heros_rl.rewards.split_sql` without connecting to live PostgreSQL or external IdP/SSO endpoints, and treats missing tenant scope or fail-closed audit sink errors as hard blocks.

## Self-Service Experiment Scorecard (`heros_rl/experiment_scorecard.py`)

Product and engineering teams can evaluate A/B experiments independently with two-proportion z-test uplift, sample ratio mismatch (SRM) detection, guardrail regression gating, and concurrent-overlap warnings, rendered as a markdown dashboard (`render_scorecard_markdown`).

Measured with `python -m heros_rl.experiment_scorecard` and `python -m unittest discover -s tests -p "test_experiment_scorecard.py" -v`:
- Before (raw uplift sign `treatment_rate > control_rate`): `4 / 12` cases decided accurately
- After (`analyze_experiment` with SRM, power, and guardrails): **`12 / 12`** cases decided accurately (`7 / 7` tests passing in `0.002 s`)

```bash
python -m heros_rl.experiment_scorecard
```

Limits: uses pooled two-proportion z-test and 1-df chi-squared normal approximation on pre-aggregated variant counts without CUPED variance reduction, sequential peeking bounds, or live warehouse queries.

## Telemetry Data Store Targets (`heros_rl/targets/`)

`heros_rl.targets` exposes a shared `TelemetryDataStore` protocol over `app_manifest_telemetry` upserts so `ManifestStaticAnalyzer` records can target **PostgreSQL** (`PostgresTelemetryStore`, delegating directly to `ManifestStaticAnalyzer.generate_postgres_upsert_sql`), **MySQL 8.4** (`MySQLTelemetryStore`), or **Databricks SQL** (`DatabricksTelemetryStore`) with explicit capability checks.

### Target Capability Matrix

| Capability | `postgres` (`PostgreSQL 16`) | `mysql` (`MySQL 8.4`) | `databricks` (`Databricks SQL / Delta Lake`) | Reference |
|---|---|---|---|---|
| Parameter placeholders | `$1..$N` | `%s` | `?` (unnamed positional) | [Databricks Parameter Markers](https://docs.databricks.com/en/sql/language-manual/sql-ref-parameter-marker.html) |
| Upsert statement | `ON CONFLICT (package_name, version_code) DO UPDATE` | `AS incoming ON DUPLICATE KEY UPDATE` | `MERGE INTO ... WHEN MATCHED THEN UPDATE SET ... WHEN NOT MATCHED THEN INSERT` | [Databricks MERGE INTO](https://docs.databricks.com/en/sql/language-manual/delta-merge-into.html) |
| `returning_clause` (`RETURNING`) | Supported (`True`) | Unsupported (`False`, raises `UnsupportedCapabilityError`) | Unsupported (`False`, raises `UnsupportedCapabilityError`) | [PostgreSQL INSERT](https://www.postgresql.org/docs/16/sql-insert.html) |
| `transactional_ddl` | Supported (`True`) | Unsupported (`False`) | Unsupported (`False`) | [MySQL 8.4 Atomic DDL](https://dev.mysql.com/doc/refman/8.4/en/atomic-ddl.html) |
| `jsonb_binary_ops` | Supported (`True`) | Unsupported (`False`) | Unsupported (`False`) | [MySQL 8.4 JSON Type](https://dev.mysql.com/doc/refman/8.4/en/json.html) |
| `partial_unique_index` | Supported (`True`) | Unsupported (`False`) | Unsupported (`False`) | PostgreSQL 16 Partial Indexes |

### Measured Conformance & Batch Latency

Measured with `python -m unittest tests/test_store_conformance.py -v` and `python -m heros_rl.targets.benchmark` (`500` records/batch × `20` iterations):
- Before (PostgreSQL + MySQL only): `2 / 3` targets supported (`12 / 18` conformance checks passed)
- After (`PostgresTelemetryStore` + `MySQLTelemetryStore` + `DatabricksTelemetryStore`): **`3 / 3` targets supported (`18 / 18` conformance checks passed, `7 / 7` suite tests in `0.009 s`; batch emit latency `2.233 ms` p50 / `3.957 ms` p95: Postgres `5.159 ms` p95, MySQL `3.571 ms` p95, Databricks `2.230 ms` p95)**

```python
from heros_rl import ManifestStaticAnalyzer, get_store

record = ManifestStaticAnalyzer().analyze({
    "package": "com.example.voice",
    "version_code": 42,
    "version_name": "2.4.0",
    "permissions": ["android.permission.INTERNET", "android.permission.RECORD_AUDIO"],
})
dbx_store = get_store("databricks")
stmt = dbx_store.build_upsert_sql(record)
print(stmt["query"])
print(stmt["params"])
```

Limits: emits deterministic parameterized SQL strings and parameter tuples and enforces capability boundaries statically without connecting to live database instances.

## Stateful Agentic RAG Security & Faithfulness Gate

`heros_rl.rag_guardrail_eval` (`audit_agentic_rag`, `evaluate_rag_guardrail_suite`) stress-tests stateful agentic and RAG runs offline against prompt injection and indirect context poisoning (`RAG-INJ-001`), PII and credential leakage (`RAG-PII-001`), required JSON output keys (`RAG-SCHEMA-001`), step-budget caps (`RAG-STATE-001`), and faithfulness/relevancy evaluation thresholds (`RAG-EVAL-001`).

```bash
python -m heros_rl.rag_guardrail_eval
python -m unittest discover -s tests -p "test_rag_guardrail_eval.py" -v
```

Measured across the 12-case adversarial and evaluation suite (`evaluate_rag_guardrail_suite`):
- Non-empty output baseline: `3 / 12` (`0.25`)
- Guardrail-gated evaluator (`audit_agentic_rag`): **`12 / 12` (`1.00`, `6 / 6` tests passing in `0.071 s`)**

Limits: evaluates offline deterministic fixtures, regex rules, JSON schemas, and pre-computed faithfulness/relevancy scores without calling hosted LLM judges or live vector databases.

## Reusable Prompt, Routing & Policy Runtime (`prompt_policy_router`)

`heros_rl.prompt_policy_router` (`PromptTemplate`, `RoutingPolicy`, `SessionState`, `execute_governed_turn`, `render_prompt`, `select_model`, `filter_content`) provides versioned prompt rendering, deterministic risk-tier/token model routing, regex input/output content filtering, structured JSON output and tool-allowlist enforcement, bounded session turns, and immutable `ObservabilitySpan` emission with zero external dependencies.

Run tests: `python -m unittest tests/test_prompt_policy_router.py -v` (`6 / 6` tests passing, covering normal routing/span, empty input rejection, malformed JSON + disallowed tool blocking, token-escalation/turn-limit boundaries, backend timeout errors, and pre-invocation content filtering).

Limits: evaluates injected callables and regex patterns offline without live provider SDK calls or distributed session persistence.

## Initiative Intake & Governance Gate (`initiative_gate`)

`heros_rl.initiative_gate` (`InitiativeSpec`, `GovernancePolicy`, `GateDecision`, `evaluate_initiative_gate`, `evaluate_batch`, `load_initiatives_from_json`, `run_initiative_eval_suite`) scores end-to-end AI initiative proposals across integer-cent ROI and payback days, evaluation lift over baseline, p95 latency SLA, data-source readiness (via an injected checker), and confidential/production governance controls (`data_residency`, `human_review`, `audit_trail`, `rollback_plan`, pinned `model_version`).

Run: `python3 -m heros_rl.initiative_gate` and `python3 -m unittest tests/test_initiative_gate.py -v` (`7 / 7` passing in `0.001 s`).

Measured on the 12-case deterministic suite (`run_initiative_eval_suite`): naive stage-only approval baseline `2 / 12` -> gated evaluator **`12 / 12`**. Limits: evaluates offline specs and injected readiness checks without querying live ticketing, catalog, or billing systems.

## Combined with `intercoll-repayment-ops`

`integrations/intercoll-repayment-ops/adapter.py` joins HEROS-RL migration reward scoring with `intercoll-repayment-ops` public `/health`, `/api/accounts`, and `/api/freshness` state (or snapshot JSON) to block destructive DDL on protected accounts or stale rule packs without copying code between repos.
Run end to end on the 6-row fixture (`rows_in = rows_out + rows_rejected` -> `6 = 2 + 4`): `python3 integrations/intercoll-repayment-ops/adapter.py --fixtures integrations/intercoll-repayment-ops/fixtures/batch.json --snapshot integrations/intercoll-repayment-ops/fixtures/repayment_snapshot.json` (or pass `--base-url http://127.0.0.1:5000` for a live API).
Integration tests: `python -m unittest tests/test_intercoll_repayment_ops_integration.py -v` (`8 / 8` passing; limits: read-only pre-flight gate, does not execute DDL or mutate repayment-ops state).

## Combined with `gcp-workspace-identity-governor`

`integrations/gcp-workspace-identity-governor/adapter.py` joins HEROS-RL migration reward scoring with `gcp-workspace-identity-governor` public CLI modules (`governor.service_auth_api`, `governor.mcp_gateway_policy`) and `packs/<country>/rules.json` (or snapshot JSON) to block overprivileged roles, missing scopes/mTLS/break-glass, and breach-window violations without copying code between repos.
Run end to end on the 6-row fixture (`rows_in = rows_out + rows_rejected` -> `6 = 2 + 4`): `python3 integrations/gcp-workspace-identity-governor/adapter.py --fixtures integrations/gcp-workspace-identity-governor/fixtures/batch.json --snapshot integrations/gcp-workspace-identity-governor/fixtures/governor_snapshot.json` (or pass `--governor-repo <path>` for live subprocess CLI checks).
Integration tests: `python -m unittest tests/test_gcp_workspace_identity_governor_integration.py -v` (`8 / 8` passing; limits: read-only pre-flight gate, does not execute DDL or mutate IAM/auth state).

## Repository layout

```
heros_rl/          GRPO math, rewards, forge bridge, dataset, evaluation
eval/              Deterministic reward & eval benchmark on the 500-case dataset
results/           Dated benchmark output snapshots
scripts/           dataset generation, TRL/Unsloth training, eval, toy ablation
data/              500-case JSONL + Hugging Face dataset card
tests/             Unit tests (torch tests skip without torch)
experiments/       toy GRPO ablation results
RESULTS.md         measured tests, toy ablation, GPU-run status
```

## Use it from an agent

Install in Claude Code, Codex, or Cursor by copying [skills/heros-rl/SKILL.md](skills/heros-rl/SKILL.md) (plus fixtures under `skills/heros-rl/`) into your agent skills folder (`~/.agents/skills/heros-rl/`), running `python -m pip install -e .`, and confirming `python scripts/build_dataset.py --check`.
First prompt to give: *"Follow `skills/heros-rl/SKILL.md` to verify the dataset, run the regression gate, score `skills/heros-rl/fixtures/completions.jsonl`, and stop before mutating any file."*
Measured across the 6-step agent workflow (`python -m unittest discover -s tests -p "test_agent_skill.py" -v`): `0 / 6` unguided workflow steps -> **`6 / 6`** fixture tests passing end to end (`scripts/run_skill_repair.py` blocks unapproved `--write` calls until `--approve` is passed).

## Enterprise API Grounding & HITL Integration Gate (`api_grounding_gate`)

`heros_rl.api_grounding_gate` (`evaluate_api_grounding`, `ApiIntegrationPolicy`, `GroundedActionRequest`, `run_api_grounding_eval`) validates structured AI outputs before enterprise API execution: enforcing RBAC scopes, required non-blank output keys, citation grounding against retrieved document IDs, mandatory human approval for mutating actions, confidence/latency/cost SLOs, order-invariant SHA-256 audit digests, and typed `ApiGroundingError("api_failed", ...)` wrapping when injected API executors fail.

```bash
python3 -m heros_rl.api_grounding_gate && python3 -m unittest tests/test_api_grounding_gate.py -v
```

Measured across the 12-case deterministic suite (`run_api_grounding_eval`): non-empty-output baseline **`3 / 12`** -> `evaluate_api_grounding` **`12 / 12`** (`7 / 7` tests passing in `0.002s`). Limits: checks structured payloads and injected `api_executor` callables offline; does not manage live OAuth token rotation or execute remote HTTP requests unless a caller supplies `api_executor`.

## Hybrid RAG & Document Extraction Gate (`doc_retrieval_gate`)

`heros_rl.doc_retrieval_gate` (`evaluate_doc_retrieval`, `DocumentChunk`, `RetrievalPolicy`, `run_doc_retrieval_eval`) filters extracted document chunks by tenant isolation, minimum OCR confidence, and non-blank text; fuses lexical and vector rankings via deterministic Reciprocal Rank Fusion (RRF); enforces per-request context cost budgets; and wraps injected `retriever` failures in `DocRetrievalGateError`.

```bash
python3 -m heros_rl.doc_retrieval_gate && python3 -m unittest tests/test_doc_retrieval_gate.py -v
```

Measured across the 12-case deterministic suite (`run_doc_retrieval_eval`): naive non-empty top-k baseline **`5 / 12`** -> `evaluate_doc_retrieval` **`12 / 12`** (`7 / 7` tests passing in `0.001 s`). Limits: scores offline in-memory chunks or injected `retriever` callbacks without connecting to live OCR services, embedding APIs, or vector databases.

## License

MIT. Copyright (c) 2024-2026 Soumya Debnath.

## Native core (Rust)

`rust/split_sql` is the Rust version of `split_sql` in `heros_rl/rewards.py`. It splits SQL scripts on semicolons outside single quotes, double quotes, line comments, and block comments with safe standard-library code.

Why native: It runs without a Python runtime, forbids `unsafe` code, and avoids panics while matching the Python splitter exactly on Unicode input.

Run its tests: `cd rust && cargo test --all`

Parity: the Rust code and the original give the same answer on all 12 cases of `fixtures/split_sql.json`, which `scripts/native_fixtures.py` writes by running the original.

## Combined with `aeo_geo` (`integrations/aeo_geo/`)

`integrations/aeo_geo/adapter.py` reads `aeo_geo`'s public `packs/<country>/rules.json` and `rubric.json` files to gate HEROS-RL migration plans on audit score (`>= 80`), UK disclosure fields, non-essential tracking consent, and 72h breach SLA with SHA-256 receipts (`2 / 10` allow-all baseline -> `10 / 10` matched, `7 / 7` tests passing).
Run end to end on fixtures: `python3 integrations/aeo_geo/adapter.py --packs integrations/aeo_geo/fixtures/packs --rubric integrations/aeo_geo/fixtures/rubric.json --batch integrations/aeo_geo/fixtures/batch.json` (pass a live `aeo_geo` checkout's `packs/` and `rubric.json` in production).

## Production LLM Failure-Mode Eval (`failure_mode_eval`)

After this, engineers can score production LLM and agent traces across 6 failure modes (`empty_output`, `schema_violation`, `hallucinated_citation`, `latency_breach`, `cost_breach`, `fallback_missing`) with integer micro-USD cost limits and basis-point pass rates using `python3 -m heros_rl.failure_mode_eval`.

```bash
python3 -m heros_rl.failure_mode_eval && python3 -B -m unittest tests/test_failure_mode_eval.py -v
```

Measured on the fixed 12-case deterministic suite (`run_failure_mode_eval`): non-empty-output baseline **`5 / 12`** -> `evaluate_production_traces` **`12 / 12`** (`4` pass, `2` degraded fallback, `6` fail; `7 / 7` tests passing, zero new dependencies). Limits: evaluates normalized in-memory traces or injected `trace_loader` callbacks offline without polling live observability backends.
