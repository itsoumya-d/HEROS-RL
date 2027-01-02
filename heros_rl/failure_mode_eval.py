"""Production LLM failure-mode evaluation and observability gate."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json


class FailureModeEvalError(ValueError):
    """Typed error raised on invalid traces, policies, or failing trace loaders."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class EvalPolicy:
    """Bounded runtime, cost, and contract limits for production LLM traces."""

    max_latency_ms: int = 2000
    max_cost_microusd: int = 25000
    required_keys: tuple[str, ...] = ("answer", "citations")


@dataclass(frozen=True)
class TraceRecord:
    """Normalized trace emitted by one LLM or agent execution."""

    trace_id: str
    output_text: str
    output_keys: tuple[str, ...]
    retrieved_ids: tuple[str, ...]
    cited_ids: tuple[str, ...]
    latency_ms: int
    cost_microusd: int
    upstream_error: bool = False
    used_fallback: bool = False


@dataclass(frozen=True)
class TraceVerdict:
    """Deterministic failure-mode classification for a single trace."""

    trace_id: str
    verdict: str  # "pass" | "degraded_fallback" | "fail"
    failure_modes: tuple[str, ...]


def _check_non_neg_int(val: object, field: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise FailureModeEvalError("MALFORMED_INPUT", f"'{field}' must be a non-negative integer")
    return val


def _validate_policy(policy: EvalPolicy) -> None:
    if not isinstance(policy, EvalPolicy):
        raise FailureModeEvalError("MALFORMED_INPUT", "policy must be an EvalPolicy instance")
    if _check_non_neg_int(policy.max_latency_ms, "policy.max_latency_ms") <= 0:
        raise FailureModeEvalError("MALFORMED_INPUT", "'policy.max_latency_ms' must be > 0")
    if _check_non_neg_int(policy.max_cost_microusd, "policy.max_cost_microusd") <= 0:
        raise FailureModeEvalError("MALFORMED_INPUT", "'policy.max_cost_microusd' must be > 0")


def evaluate_trace(trace: TraceRecord, policy: EvalPolicy | None = None) -> TraceVerdict:
    """Classify one normalized LLM trace across 6 production failure modes."""
    if not isinstance(trace, TraceRecord):
        raise FailureModeEvalError("MALFORMED_INPUT", "trace must be a TraceRecord instance")
    if not isinstance(trace.trace_id, str) or not trace.trace_id.strip():
        raise FailureModeEvalError("EMPTY_INPUT", "trace_id must be a non-empty string")
    if not isinstance(trace.output_text, str):
        raise FailureModeEvalError("MALFORMED_INPUT", "output_text must be a string")
    if not isinstance(trace.upstream_error, bool) or not isinstance(trace.used_fallback, bool):
        raise FailureModeEvalError("MALFORMED_INPUT", "upstream_error and used_fallback must be booleans")

    active = policy if policy is not None else EvalPolicy()
    _validate_policy(active)
    latency = _check_non_neg_int(trace.latency_ms, "latency_ms")
    cost = _check_non_neg_int(trace.cost_microusd, "cost_microusd")

    modes: list[str] = []
    if not trace.output_text.strip():
        modes.append("empty_output")
    present_keys = {k.strip() for k in trace.output_keys if isinstance(k, str) and k.strip()}
    if not set(active.required_keys).issubset(present_keys):
        modes.append("schema_violation")
    retrieved = {rid.strip() for rid in trace.retrieved_ids if isinstance(rid, str) and rid.strip()}
    cited = {cid.strip() for cid in trace.cited_ids if isinstance(cid, str) and cid.strip()}
    if not cited.issubset(retrieved):
        modes.append("hallucinated_citation")
    if latency > active.max_latency_ms:
        modes.append("latency_breach")
    if cost > active.max_cost_microusd:
        modes.append("cost_breach")
    if trace.upstream_error and not trace.used_fallback:
        modes.append("fallback_missing")

    if modes:
        verdict = "fail"
    elif trace.upstream_error and trace.used_fallback:
        verdict = "degraded_fallback"
    else:
        verdict = "pass"
    return TraceVerdict(trace_id=trace.trace_id.strip(), verdict=verdict, failure_modes=tuple(modes))


def evaluate_production_traces(
    traces: Sequence[TraceRecord] | None = None,
    *,
    policy: EvalPolicy | None = None,
    trace_loader: Callable[[], Sequence[TraceRecord]] | None = None,
) -> dict[str, object]:
    """Evaluate a batch of production traces and summarize pass/fallback/failure counts."""
    raw: object = traces
    if trace_loader is not None:
        try:
            raw = trace_loader()
        except FailureModeEvalError:
            raise
        except Exception as exc:
            raise FailureModeEvalError("SOURCE_ERROR", f"trace_loader failed: {exc}") from exc
        if not isinstance(raw, (list, tuple)):
            raise FailureModeEvalError("SOURCE_ERROR", "trace_loader must return a list or tuple of TraceRecord")
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise FailureModeEvalError("EMPTY_INPUT", "At least one TraceRecord is required")

    verdicts = [evaluate_trace(item, policy) for item in raw]
    passed = sum(1 for v in verdicts if v.verdict == "pass")
    fallback = sum(1 for v in verdicts if v.verdict == "degraded_fallback")
    failed = sum(1 for v in verdicts if v.verdict == "fail")
    mode_counts: dict[str, int] = {}
    for v in verdicts:
        for m in v.failure_modes:
            mode_counts[m] = mode_counts.get(m, 0) + 1
    return {
        "total": len(verdicts),
        "passed_count": passed,
        "fallback_count": fallback,
        "failed_count": failed,
        "pass_rate_bps": ((passed + fallback) * 10000) // len(verdicts),
        "failure_mode_counts": mode_counts,
        "verdicts": verdicts,
    }


def _fixed_eval_cases() -> list[tuple[TraceRecord, str]]:
    ok_keys = ("answer", "citations")
    return [
        (TraceRecord("c01", "Grounded answer [s1].", ok_keys, ("s1",), ("s1",), 320, 900), "pass"),
        (TraceRecord("c02", "Multi-source [s1][s2].", ok_keys, ("s1", "s2"), ("s1", "s2"), 880, 4100), "pass"),
        (TraceRecord("c03", "Cached answer.", ok_keys, ("s1",), (), 120, 100), "pass"),
        (TraceRecord("c04", "Exact limit.", ok_keys, ("s1",), ("s1",), 2000, 25000), "pass"),
        (TraceRecord("c05", "Fallback reply.", ok_keys, ("s1",), ("s1",), 950, 2200, True, True), "degraded_fallback"),
        (TraceRecord("c06", "Fallback safe.", ok_keys, ("s2",), ("s2",), 1400, 1800, True, True), "degraded_fallback"),
        (TraceRecord("c07", "   ", ok_keys, ("s1",), (), 200, 500), "fail"),
        (TraceRecord("c08", "Missing key.", ("answer",), ("s1",), (), 300, 700), "fail"),
        (TraceRecord("c09", "Fake cite [s9].", ok_keys, ("s1",), ("s9",), 400, 1100), "fail"),
        (TraceRecord("c10", "Too slow.", ok_keys, ("s1",), ("s1",), 2001, 1100), "fail"),
        (TraceRecord("c11", "Too costly.", ok_keys, ("s1",), ("s1",), 400, 25001), "fail"),
        (TraceRecord("c12", "Raw error leaked.", ok_keys, ("s1",), ("s1",), 500, 900, True, False), "fail"),
    ]


def run_failure_mode_eval() -> dict[str, object]:
    """Run the fixed 12-case suite comparing non-empty baseline vs full failure-mode gate."""
    cases = _fixed_eval_cases()
    summary = evaluate_production_traces([rec for rec, _ in cases])
    verdicts = summary["verdicts"]
    assert isinstance(verdicts, list)
    baseline_matched = sum(
        1 for (rec, exp), _ in zip(cases, verdicts) if (("pass" if rec.output_text.strip() else "fail") == exp)
    )
    gate_matched = sum(1 for (_, exp), v in zip(cases, verdicts) if v.verdict == exp)
    return {
        "total_cases": len(cases),
        "baseline_matched": baseline_matched,
        "gate_matched": gate_matched,
        "passed_count": summary["passed_count"],
        "fallback_count": summary["fallback_count"],
        "failed_count": summary["failed_count"],
        "pass_rate_bps": summary["pass_rate_bps"],
        "failure_mode_counts": summary["failure_mode_counts"],
    }


if __name__ == "__main__":
    print(json.dumps(run_failure_mode_eval(), indent=2, sort_keys=True))
