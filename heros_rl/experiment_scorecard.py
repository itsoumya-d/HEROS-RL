# SPDX-License-Identifier: MIT
"""Self-service A/B experiment scorecard with SRM, guardrail, and overlap checks."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple


class ExperimentError(ValueError):
    """Raised when experiment inputs, files, or runtime checks fail validation."""


@dataclass(frozen=True)
class VariantStats:
    name: str
    exposures: int
    conversions: int

@dataclass(frozen=True)
class GuardrailMetric:
    name: str
    control_value: float
    treatment_value: float
    max_regression: float
    higher_is_better: bool = True

@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    team: str
    control: VariantStats
    treatment: VariantStats
    guardrails: Tuple[GuardrailMetric, ...] = ()
    alpha: float = 0.05
    min_exposures: int = 100
    expected_treatment_share: float = 0.5
    overlapping_experiments: Tuple[str, ...] = ()

@dataclass(frozen=True)
class ExperimentDecision:
    experiment_id: str
    team: str
    decision: str
    control_rate: float
    treatment_rate: float
    uplift_abs: float
    uplift_rel: Optional[float]
    z_score: float
    p_value: float
    srm_chi2: float
    srm_p_value: float
    guardrail_failures: Tuple[str, ...]
    warnings: Tuple[str, ...]

def _two_sided_normal_p(z_score: float) -> float:
    return max(0.0, min(1.0, math.erfc(abs(z_score) / math.sqrt(2.0))))

def _validate_variant(v: VariantStats, label: str) -> None:
    if not isinstance(v, VariantStats) or not isinstance(v.name, str) or not v.name.strip():
        raise ExperimentError(f"{label} must be a VariantStats with a non-empty name.")
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in (v.exposures, v.conversions)):
        raise ExperimentError(f"{label} counts must be non-negative integers.")
    if v.conversions > v.exposures:
        raise ExperimentError(f"{label}.conversions ({v.conversions}) cannot exceed exposures ({v.exposures}).")

def _validate_spec(spec: ExperimentSpec) -> None:
    if not isinstance(spec, ExperimentSpec) or not spec.experiment_id.strip() or not spec.team.strip():
        raise ExperimentError("spec requires non-empty experiment_id and team.")
    _validate_variant(spec.control, "control")
    _validate_variant(spec.treatment, "treatment")
    if not (0.0 < spec.alpha < 0.5) or not math.isfinite(spec.alpha):
        raise ExperimentError("alpha must be finite and strictly between 0 and 0.5.")
    if isinstance(spec.min_exposures, bool) or not isinstance(spec.min_exposures, int) or spec.min_exposures < 1:
        raise ExperimentError("min_exposures must be a positive integer.")
    if not (0.0 < spec.expected_treatment_share < 1.0) or not math.isfinite(spec.expected_treatment_share):
        raise ExperimentError("expected_treatment_share must be strictly between 0 and 1.")
    for m in spec.guardrails:
        if not m.name.strip() or not (math.isfinite(m.control_value) and math.isfinite(m.treatment_value) and math.isfinite(m.max_regression) and m.max_regression >= 0.0):
            raise ExperimentError(f"guardrail '{m.name}' requires non-empty name, finite values, and max_regression >= 0.")

def _check_srm(nc: int, nt: int, share: float) -> Tuple[float, float]:
    total = nc + nt
    if total == 0:
        return 0.0, 1.0
    ec, et = total * (1.0 - share), total * share
    chi2 = ((nc - ec) ** 2) / ec + ((nt - et) ** 2) / et
    return chi2, max(0.0, min(1.0, math.erfc(math.sqrt(chi2 / 2.0))))


def analyze_experiment(
    spec: ExperimentSpec,
    *,
    srm_alpha: float = 0.001,
    timeout_seconds: Optional[float] = None,
    clock: Callable[[], float] = time.monotonic,
) -> ExperimentDecision:
    """Analyze one A/B experiment with SRM, guardrail, power, and overlap checks."""
    started = clock()
    if not (0.0 < srm_alpha < 0.1) or not math.isfinite(srm_alpha):
        raise ExperimentError("srm_alpha must be finite and strictly between 0 and 0.1.")
    if timeout_seconds is not None and (not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0):
        raise ExperimentError("timeout_seconds must be a positive finite number.")
    _validate_spec(spec)
    if timeout_seconds is not None and (clock() - started) > timeout_seconds:
        raise ExperimentError(f"Experiment analysis timed out after {timeout_seconds}s for '{spec.experiment_id}'.")

    nc, nt = spec.control.exposures, spec.treatment.exposures
    cc, ct = spec.control.conversions, spec.treatment.conversions
    p_c = cc / nc if nc else 0.0
    p_t = ct / nt if nt else 0.0
    uplift_abs = p_t - p_c
    uplift_rel = (uplift_abs / p_c) if p_c > 0.0 else None

    srm_chi2, srm_p = _check_srm(nc, nt, spec.expected_treatment_share)
    total = nc + nt
    pooled = (cc + ct) / total if total else 0.0
    se = math.sqrt(pooled * (1.0 - pooled) * ((1.0 / nc) + (1.0 / nt))) if (nc > 0 and nt > 0) else 0.0
    z_score = (uplift_abs / se) if se > 0.0 else 0.0
    p_value = _two_sided_normal_p(z_score)

    failures: List[str] = []
    for metric in spec.guardrails:
        regression = (
            (metric.control_value - metric.treatment_value)
            if metric.higher_is_better
            else (metric.treatment_value - metric.control_value)
        )
        if regression > metric.max_regression:
            failures.append(f"{metric.name} regressed by {regression:.4g} (max {metric.max_regression:.4g})")

    warnings: List[str] = []
    if spec.overlapping_experiments:
        warnings.append(f"concurrent overlap: {', '.join(spec.overlapping_experiments)}")

    if nc < spec.min_exposures or nt < spec.min_exposures:
        decision = "HOLD_UNDERPOWERED"
        warnings.append(f"exposures below min_exposures={spec.min_exposures}")
    elif srm_p < srm_alpha:
        decision = "HOLD_SRM"
        warnings.append(f"sample ratio mismatch (chi2={srm_chi2:.2f}, p={srm_p:.4g})")
    elif failures:
        decision = "STOP"
    elif p_value < spec.alpha and uplift_abs > 0.0:
        decision = "LAUNCH"
    elif p_value < spec.alpha and uplift_abs < 0.0:
        decision = "STOP"
    else:
        decision = "ITERATE"

    return ExperimentDecision(
        experiment_id=spec.experiment_id,
        team=spec.team,
        decision=decision,
        control_rate=p_c,
        treatment_rate=p_t,
        uplift_abs=uplift_abs,
        uplift_rel=uplift_rel,
        z_score=z_score,
        p_value=p_value,
        srm_chi2=srm_chi2,
        srm_p_value=srm_p,
        guardrail_failures=tuple(failures),
        warnings=tuple(warnings),
    )


def load_experiments_from_json(path: Path) -> Tuple[ExperimentSpec, ...]:
    """Load and validate experiment specs from a JSON file."""
    if not path.is_file():
        raise ExperimentError(f"Experiment spec file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ExperimentError(f"Malformed JSON in {path}: {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise ExperimentError(f"Experiment spec file {path} must contain a non-empty JSON array.")
    specs: List[ExperimentSpec] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ExperimentError(f"Entry {idx} in {path} must be a JSON object.")
        try:
            ctrl = VariantStats(**item["control"])
            trt = VariantStats(**item["treatment"])
            guards = tuple(GuardrailMetric(**g) for g in item.get("guardrails", []))
            spec = ExperimentSpec(
                experiment_id=item["experiment_id"],
                team=item["team"],
                control=ctrl,
                treatment=trt,
                guardrails=guards,
                alpha=float(item.get("alpha", 0.05)),
                min_exposures=int(item.get("min_exposures", 100)),
                expected_treatment_share=float(item.get("expected_treatment_share", 0.5)),
                overlapping_experiments=tuple(item.get("overlapping_experiments", ())),
            )
            _validate_spec(spec)
            specs.append(spec)
        except (KeyError, TypeError, ValueError) as exc:
            raise ExperimentError(f"Invalid experiment entry {idx} in {path}: {exc}") from exc
    return tuple(specs)


def render_scorecard_markdown(decisions: Iterable[ExperimentDecision]) -> str:
    """Render a self-service markdown dashboard table from experiment decisions."""
    rows = list(decisions)
    if not rows:
        raise ExperimentError("Cannot render scorecard from an empty decisions list.")
    lines = [
        "# Experiment Scorecard",
        "",
        "| Experiment | Team | Control | Treatment | Uplift (abs) | p-value | SRM p | Decision | Notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for d in rows:
        notes = "; ".join([*d.guardrail_failures, *d.warnings]) or "ok"
        lines.append(
            f"| `{d.experiment_id}` | {d.team} | {d.control_rate * 100:.2f}% | {d.treatment_rate * 100:.2f}% "
            f"| {d.uplift_abs * 100:+.2f} pp | {d.p_value:.4g} | {d.srm_p_value:.4g} | **{d.decision}** | {notes} |"
        )
    return "\n".join(lines) + "\n"


def evaluate_experiment_suite() -> Dict[str, int]:
    """Compare naive uplift sign against full scorecard decisioning on 12 fixed cases."""
    cases: List[Tuple[ExperimentSpec, str]] = [
        (ExperimentSpec("e01", "assist", VariantStats("c", 5000, 500), VariantStats("t", 5000, 620)), "LAUNCH"),
        (ExperimentSpec("e02", "assist", VariantStats("c", 4000, 480), VariantStats("t", 4000, 590)), "LAUNCH"),
        (ExperimentSpec("e03", "mobile", VariantStats("c", 3000, 300), VariantStats("t", 3000, 308)), "ITERATE"),
        (ExperimentSpec("e04", "mobile", VariantStats("c", 3000, 300), VariantStats("t", 3000, 292)), "ITERATE"),
        (ExperimentSpec("e05", "desktop", VariantStats("c", 4000, 500), VariantStats("t", 4000, 390)), "STOP"),
        (ExperimentSpec("e06", "desktop", VariantStats("c", 5000, 500), VariantStats("t", 5000, 620), guardrails=(GuardrailMetric("p95_latency_ms", 120.0, 185.0, 15.0, higher_is_better=False),)), "STOP"),
        (ExperimentSpec("e07", "extension", VariantStats("c", 5000, 500), VariantStats("t", 5000, 620), guardrails=(GuardrailMetric("retention_d7", 0.42, 0.36, 0.02, higher_is_better=True),)), "STOP"),
        (ExperimentSpec("e08", "extension", VariantStats("c", 5000, 500), VariantStats("t", 4200, 510)), "HOLD_SRM"),
        (ExperimentSpec("e09", "platform", VariantStats("c", 2000, 200), VariantStats("t", 2500, 310)), "HOLD_SRM"),
        (ExperimentSpec("e10", "platform", VariantStats("c", 60, 6), VariantStats("t", 60, 14)), "HOLD_UNDERPOWERED"),
        (ExperimentSpec("e11", "core", VariantStats("c", 99, 10), VariantStats("t", 120, 20)), "HOLD_UNDERPOWERED"),
        (ExperimentSpec("e12", "core", VariantStats("c", 4000, 400), VariantStats("t", 4000, 500), overlapping_experiments=("exp-prompt-timing",)), "LAUNCH"),
    ]
    naive_correct = 0
    scorecard_correct = 0
    for spec, expected in cases:
        pc = spec.control.conversions / spec.control.exposures
        pt = spec.treatment.conversions / spec.treatment.exposures
        naive_dec = "LAUNCH" if pt > pc else "STOP"
        if naive_dec == expected:
            naive_correct += 1
        if analyze_experiment(spec).decision == expected:
            scorecard_correct += 1
    return {"total_cases": len(cases), "naive_correct": naive_correct, "scorecard_correct": scorecard_correct}


def main() -> int:
    stats = evaluate_experiment_suite()
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0 if stats["scorecard_correct"] == stats["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
