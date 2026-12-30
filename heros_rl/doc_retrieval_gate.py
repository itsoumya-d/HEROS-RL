# SPDX-License-Identifier: MIT
"""Hybrid RAG & document-intelligence extraction gate with RRF fusion and cost bounds."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class DocRetrievalGateError(ValueError):
    """Raised on malformed document chunks, policies, or failing retriever callbacks."""


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    chunk_id: str
    text: str
    ocr_confidence: float
    tenant_id: str
    vector_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalPolicy:
    tenant_id: str
    min_ocr_confidence: float = 0.80
    top_k: int = 3
    rrf_k: int = 60
    max_estimated_cost_usd: float = 0.05
    cost_per_1k_chars_usd: float = 0.002


@dataclass(frozen=True)
class RetrievalGateReport:
    query: str
    tenant_id: str
    allowed: bool
    selected_chunks: list[DocumentChunk]
    fused_scores: dict[str, float]
    rejected_count: int
    estimated_cost_usd: float
    reasons: list[str]


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall((text or "").lower()))


def _validate_policy(policy: RetrievalPolicy) -> None:
    if not policy.tenant_id or not policy.tenant_id.strip():
        raise DocRetrievalGateError("policy.tenant_id must be non-empty")
    if not (0.0 <= policy.min_ocr_confidence <= 1.0) or math.isnan(policy.min_ocr_confidence):
        raise DocRetrievalGateError("policy.min_ocr_confidence must be in [0.0, 1.0]")
    if policy.top_k < 1:
        raise DocRetrievalGateError("policy.top_k must be >= 1")
    if policy.rrf_k < 1:
        raise DocRetrievalGateError("policy.rrf_k must be >= 1")
    if policy.max_estimated_cost_usd <= 0.0 or math.isnan(policy.max_estimated_cost_usd):
        raise DocRetrievalGateError("policy.max_estimated_cost_usd must be > 0")


def _validate_chunk(chunk: Any) -> DocumentChunk:
    if not isinstance(chunk, DocumentChunk):
        raise DocRetrievalGateError("each chunk must be a DocumentChunk")
    if not chunk.doc_id.strip() or not chunk.chunk_id.strip() or not chunk.tenant_id.strip():
        raise DocRetrievalGateError("chunk doc_id, chunk_id, and tenant_id must be non-empty")
    if not isinstance(chunk.text, str):
        raise DocRetrievalGateError("chunk text must be a string")
    if math.isnan(chunk.ocr_confidence) or math.isinf(chunk.ocr_confidence) or not (0.0 <= chunk.ocr_confidence <= 1.0):
        raise DocRetrievalGateError(f"chunk {chunk.chunk_id} ocr_confidence must be in [0.0, 1.0]")
    if math.isnan(chunk.vector_score) or math.isinf(chunk.vector_score):
        raise DocRetrievalGateError(f"chunk {chunk.chunk_id} vector_score must be finite")
    return chunk


def evaluate_doc_retrieval(
    query: str,
    chunks: Sequence[DocumentChunk],
    policy: RetrievalPolicy,
    *,
    retriever: Callable[[str], Sequence[DocumentChunk]] | None = None,
) -> RetrievalGateReport:
    """Filter, fuse (lexical + vector RRF), and cost-gate extracted document chunks."""
    if not isinstance(query, str) or not query.strip():
        raise DocRetrievalGateError("query must be a non-empty string")
    _validate_policy(policy)

    if retriever is not None:
        try:
            chunks = retriever(query)
        except Exception as exc:
            raise DocRetrievalGateError(f"retriever failed: {exc}") from exc
    if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
        raise DocRetrievalGateError("chunks must be a sequence of DocumentChunk")

    eligible: list[DocumentChunk] = []
    rejected = 0
    for raw in chunks:
        chunk = _validate_chunk(raw)
        if chunk.tenant_id != policy.tenant_id:
            rejected += 1
            continue
        if chunk.ocr_confidence < policy.min_ocr_confidence:
            rejected += 1
            continue
        if not chunk.text.strip():
            rejected += 1
            continue
        eligible.append(chunk)

    if not eligible:
        return RetrievalGateReport(
            query=query,
            tenant_id=policy.tenant_id,
            allowed=False,
            selected_chunks=[],
            fused_scores={},
            rejected_count=rejected,
            estimated_cost_usd=0.0,
            reasons=["NO_ELIGIBLE_CHUNKS"],
        )

    q_tokens = _tokenize(query)

    def _lex_score(c: DocumentChunk) -> float:
        if not q_tokens:
            return 0.0
        return len(q_tokens & _tokenize(c.text)) / len(q_tokens)

    lex_ranked = sorted(eligible, key=lambda c: (-_lex_score(c), c.chunk_id))
    vec_ranked = sorted(eligible, key=lambda c: (-c.vector_score, c.chunk_id))

    rrf: dict[str, float] = {}
    for rank, c in enumerate(lex_ranked, start=1):
        rrf[c.chunk_id] = rrf.get(c.chunk_id, 0.0) + 1.0 / (policy.rrf_k + rank)
    for rank, c in enumerate(vec_ranked, start=1):
        rrf[c.chunk_id] = rrf.get(c.chunk_id, 0.0) + 1.0 / (policy.rrf_k + rank)

    ordered = sorted(eligible, key=lambda c: (-rrf[c.chunk_id], c.chunk_id))
    selected = ordered[: policy.top_k]
    total_chars = sum(len(c.text) for c in selected)
    est_cost = round((total_chars / 1000.0) * policy.cost_per_1k_chars_usd, 6)

    reasons: list[str] = []
    allowed = True
    if est_cost > policy.max_estimated_cost_usd:
        allowed = False
        reasons.append(f"COST_BUDGET_EXCEEDED: {est_cost:.6f} > {policy.max_estimated_cost_usd:.6f}")

    return RetrievalGateReport(
        query=query,
        tenant_id=policy.tenant_id,
        allowed=allowed,
        selected_chunks=selected if allowed else [],
        fused_scores={c.chunk_id: round(rrf[c.chunk_id], 6) for c in selected},
        rejected_count=rejected,
        estimated_cost_usd=est_cost,
        reasons=reasons,
    )


def run_doc_retrieval_eval() -> dict[str, int]:
    """Compare naive non-empty top-k baseline against gated hybrid retrieval on 12 cases."""
    policy = RetrievalPolicy(tenant_id="tenant-eu", min_ocr_confidence=0.80, top_k=2, max_estimated_cost_usd=0.01)
    good_a = DocumentChunk("d1", "c1", "rental fleet insurance policy deductible summary", 0.95, "tenant-eu", 0.88)
    good_b = DocumentChunk("d2", "c2", "invoice VAT compliance archive retention", 0.91, "tenant-eu", 0.72)
    low_ocr = DocumentChunk("d3", "c3", "rental fleet insurance blurred scan", 0.42, "tenant-eu", 0.99)
    other_tenant = DocumentChunk("d4", "c4", "rental fleet insurance confidential", 0.98, "tenant-us", 0.97)
    empty_text = DocumentChunk("d5", "c5", "   ", 0.95, "tenant-eu", 0.90)
    huge_chunk = DocumentChunk("d6", "c6", "x" * 12000, 0.95, "tenant-eu", 0.95)
    boundary_ok = DocumentChunk("d7", "c7", "rental contract boundary test", 0.80, "tenant-eu", 0.80)
    boundary_bad = DocumentChunk("d8", "c8", "rental contract below threshold", 0.799, "tenant-eu", 0.99)

    cases: list[tuple[list[DocumentChunk], bool, str]] = [
        ([good_a, good_b], True, "c1"),
        ([good_a, low_ocr], True, "c1"),
        ([good_a, other_tenant], True, "c1"),
        ([boundary_ok], True, "c7"),
        ([low_ocr], False, ""),
        ([other_tenant], False, ""),
        ([empty_text], False, ""),
        ([huge_chunk], False, ""),
        ([boundary_bad], False, ""),
        ([], False, ""),
        ([low_ocr, other_tenant], False, ""),
        ([empty_text, boundary_bad], False, ""),
    ]

    naive_matched = 0
    gated_matched = 0
    for ch, expect_allow, expect_top in cases:
        naive_allow = len(ch) > 0
        if naive_allow == expect_allow:
            naive_matched += 1
        rep = evaluate_doc_retrieval("rental fleet insurance", ch, policy)
        ok = rep.allowed == expect_allow and (not expect_top or (rep.selected_chunks and rep.selected_chunks[0].chunk_id == expect_top))
        if ok:
            gated_matched += 1
    return {"total": len(cases), "naive_matched": naive_matched, "gated_matched": gated_matched}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run hybrid RAG and document-extraction gate eval.")
    parser.parse_args()
    print(json.dumps(run_doc_retrieval_eval()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
