# HEROS-RL Agent Skill

Use this skill whenever operating in a `HEROS-RL` checkout from Claude Code, Codex, or Cursor to verify migration datasets, run static exploit and SQL safety gates, score offline model completions without a GPU, and preview bounded verify-and-repair fixes while keeping any file mutation behind explicit human approval.

## Workflow Steps

1. Run the core test suite before making any changes.
   ```bash
   python -m unittest discover -s tests -v
   ```
   Good result: all non-torch unit tests report `OK` with zero failures.

2. Verify deterministic 500-case dataset reproducibility without modifying committed data.
   ```bash
   python scripts/build_dataset.py --check
   ```
   Good result: prints `Dataset matches a fresh deterministic generation` and exits `0`.

3. Run the deterministic static exploit & CI regression gate on PostgreSQL RLS, webhooks, SSRF, and tool calls.
   ```bash
   python -m heros_rl.exploit_regression
   ```
   Good result: outputs `12 / 12` cases caught cleanly and exits `0`.

4. Score pre-generated migration completions offline (zero GPU required) against the deterministic `RewardFunction`. Write output to a temporary path so the git tree stays clean.
   ```bash
   python scripts/score_completions.py --completions skills/heros-rl/fixtures/completions.jsonl --output /tmp/heros_rl_scores.json
   ```
   Good result: JSON summary printed with `"pass@1": 1.0` and `"count": 3`.

5. Preview a verify-and-repair check in dry-run mode (never modifies files on disk):
   ```bash
   python scripts/run_skill_repair.py --input path/to/payload.json
   ```
   To write the repaired JSON to disk, **stop and ask the human for approval first**, then pass `--approve` explicitly:
   ```bash
   python scripts/run_skill_repair.py --input path/to/payload.json --write path/to/repaired.json --approve
   ```
   Good result: exits `0` cleanly when valid; refuses any `--write` without `--approve` (exit `2`).

6. Regenerate dataset only after explicit user confirmation (`build_dataset.py` overwrites `data/heros_migration_500.jsonl`).
   ```bash
   # Requires explicit human confirmation before running without --check
   python scripts/build_dataset.py
   ```
   Good result: writes deterministic JSONL matching `--seed 42 --count 500`.
