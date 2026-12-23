# SPDX-License-Identifier: MIT
"""Reusable prompt management, model routing, content filtering, and policy runtime."""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable


class PromptPolicyError(RuntimeError):
    """Raised on malformed specs, missing variables, policy denials, or backend failures."""


@dataclass(frozen=True)
class PromptTemplate:
    """Versioned prompt template with declared variables and required JSON output keys."""

    prompt_id: str
    version: str
    template: str
    required_vars: tuple[str, ...] = ()
    schema_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class RoutingPolicy:
    """Declarative routing, safety filter, and tool-allowlist rules."""

    default_model: str
    routes: dict[str, str]
    allowed_tools: frozenset[str] = frozenset()
    blocked_patterns: tuple[str, ...] = ()
    max_prompt_chars: int = 4000
    token_escalation_threshold: int = 2000
    escalation_model: str = ""
    require_structured_output: bool = True


@dataclass
class SessionState:
    """Bounded multi-turn session state keyed by tenant and session ID."""

    session_id: str
    tenant_id: str
    max_turns: int = 10
    turns: int = 0


@dataclass(frozen=True)
class ObservabilitySpan:
    """Immutable trace record emitted for every governed turn."""

    trace_id: str
    session_id: str
    tenant_id: str
    prompt_id: str
    prompt_version: str
    model: str
    status: str
    latency_ms: float
    violations: tuple[str, ...] = ()


@dataclass(frozen=True)
class TurnResult:
    """Result returned by execute_governed_turn."""

    allowed: bool
    model: str
    parsed_output: dict[str, Any] | None
    violations: tuple[str, ...]
    span: ObservabilitySpan
    rendered_prompt: str = field(repr=False, default="")


def render_prompt(tpl: PromptTemplate, variables: dict[str, Any]) -> str:
    """Render a versioned prompt template, rejecting empty or missing variables."""
    if not tpl.prompt_id.strip() or not tpl.version.strip() or not tpl.template.strip():
        raise PromptPolicyError("prompt template requires non-empty prompt_id, version, and template")
    if not isinstance(variables, dict):
        raise PromptPolicyError("prompt variables must be a dict")
    missing = [k for k in tpl.required_vars if k not in variables or str(variables[k]).strip() == ""]
    if missing:
        raise PromptPolicyError(f"missing required prompt variable(s): {', '.join(missing)}")
    try:
        return tpl.template.format(**variables)
    except (KeyError, ValueError, IndexError) as exc:
        raise PromptPolicyError(f"failed to render prompt '{tpl.prompt_id}': {exc}") from exc


def select_model(risk_tier: str, estimated_tokens: int, policy: RoutingPolicy) -> str:
    """Deterministically select a model from risk tier and token budget."""
    if isinstance(estimated_tokens, bool) or not isinstance(estimated_tokens, int) or estimated_tokens < 0:
        raise PromptPolicyError(f"estimated_tokens must be a non-negative int, got {estimated_tokens!r}")
    if not policy.default_model.strip():
        raise PromptPolicyError("routing policy default_model must be non-empty")
    tier = risk_tier.strip().lower()
    if not tier:
        raise PromptPolicyError("risk_tier must be non-empty")
    if policy.escalation_model and estimated_tokens >= policy.token_escalation_threshold:
        return policy.escalation_model
    return policy.routes.get(tier, policy.default_model)


def filter_content(text: str, blocked_patterns: tuple[str, ...]) -> list[str]:
    """Return all blocked regex patterns matched in text."""
    hits: list[str] = []
    for pattern in blocked_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            hits.append(pattern)
    return hits


def _validate_structured_output(
    raw: str, schema_keys: tuple[str, ...], allowed_tools: frozenset[str]
) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, [f"invalid_json:{exc.msg}"]
    if not isinstance(data, dict):
        return None, ["structured_output_not_object"]
    violations: list[str] = []
    for key in schema_keys:
        if key not in data:
            violations.append(f"missing_schema_key:{key}")
    requested_tool = data.get("tool")
    if requested_tool is not None and requested_tool not in allowed_tools:
        violations.append(f"disallowed_tool:{requested_tool}")
    return data, violations


def execute_governed_turn(
    tpl: PromptTemplate,
    variables: dict[str, Any],
    *,
    session: SessionState,
    policy: RoutingPolicy,
    risk_tier: str,
    model_fn: Callable[[str, str], str],
    estimated_tokens: int = 256,
) -> TurnResult:
    """Run one policy-governed LLM turn with routing, filtering, schema checks, and tracing."""
    t0 = time.perf_counter()
    trace_id = uuid.uuid4().hex[:12]

    if not session.session_id.strip() or not session.tenant_id.strip():
        raise PromptPolicyError("session requires non-empty session_id and tenant_id")
    if session.max_turns < 1:
        raise PromptPolicyError("session max_turns must be >= 1")
    if session.turns >= session.max_turns:
        span = ObservabilitySpan(
            trace_id, session.session_id, session.tenant_id,
            tpl.prompt_id, tpl.version, "", "blocked",
            round((time.perf_counter() - t0) * 1000.0, 3), ("session_turn_limit",),
        )
        return TurnResult(False, "", None, ("session_turn_limit",), span)

    rendered = render_prompt(tpl, variables)
    model = select_model(risk_tier, estimated_tokens, policy)
    violations: list[str] = []
    if len(rendered) > policy.max_prompt_chars:
        violations.append(f"prompt_too_long:{len(rendered)}>{policy.max_prompt_chars}")
    for pat in filter_content(rendered, policy.blocked_patterns):
        violations.append(f"input_filtered:{pat}")
    if violations:
        span = ObservabilitySpan(
            trace_id, session.session_id, session.tenant_id,
            tpl.prompt_id, tpl.version, model, "blocked",
            round((time.perf_counter() - t0) * 1000.0, 3), tuple(violations),
        )
        return TurnResult(False, model, None, tuple(violations), span, rendered)

    try:
        raw_output = model_fn(model, rendered)
    except Exception as exc:
        raise PromptPolicyError(f"model backend failed for '{model}': {exc}") from exc

    parsed: dict[str, Any] | None = None
    if not isinstance(raw_output, str) or not raw_output.strip():
        violations.append("empty_model_output")
    else:
        for pat in filter_content(raw_output, policy.blocked_patterns):
            violations.append(f"output_filtered:{pat}")
        if policy.require_structured_output:
            parsed, schema_errs = _validate_structured_output(
                raw_output, tpl.schema_keys, policy.allowed_tools
            )
            violations.extend(schema_errs)

    session.turns += 1
    allowed = not violations
    span = ObservabilitySpan(
        trace_id, session.session_id, session.tenant_id,
        tpl.prompt_id, tpl.version, model, "allowed" if allowed else "blocked",
        round((time.perf_counter() - t0) * 1000.0, 3), tuple(violations),
    )
    return TurnResult(allowed, model, parsed, tuple(violations), span, rendered)
