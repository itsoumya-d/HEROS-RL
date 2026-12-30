# SPDX-License-Identifier: MIT
import unittest

from heros_rl.doc_retrieval_gate import (
    DocRetrievalGateError,
    DocumentChunk,
    RetrievalPolicy,
    evaluate_doc_retrieval,
    run_doc_retrieval_eval,
)


class DocRetrievalGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = RetrievalPolicy(
            tenant_id="tenant-eu",
            min_ocr_confidence=0.80,
            top_k=2,
            max_estimated_cost_usd=0.01,
        )

    def test_normal_hybrid_rrf_ranking_and_tenant_filter(self) -> None:
        chunks = [
            DocumentChunk("d1", "c-best", "fleet policy renewal clause", 0.96, "tenant-eu", 0.91),
            DocumentChunk("d2", "c-weak", "unrelated cafeteria menu", 0.95, "tenant-eu", 0.25),
            DocumentChunk("d3", "c-other", "fleet policy renewal clause", 0.99, "tenant-us", 0.99),
            DocumentChunk("d4", "c-blur", "fleet policy renewal clause", 0.50, "tenant-eu", 0.99),
        ]
        rep = evaluate_doc_retrieval("fleet policy renewal", chunks, self.policy)
        self.assertTrue(rep.allowed)
        self.assertEqual([c.chunk_id for c in rep.selected_chunks], ["c-best", "c-weak"])
        self.assertEqual(rep.rejected_count, 2)
        self.assertEqual(len(rep.selected_chunks) + rep.rejected_count, len(chunks))

    def test_empty_input_denies_with_explicit_reason(self) -> None:
        rep = evaluate_doc_retrieval("fleet policy", [], self.policy)
        self.assertFalse(rep.allowed)
        self.assertEqual(rep.selected_chunks, [])
        self.assertEqual(rep.reasons, ["NO_ELIGIBLE_CHUNKS"])

    def test_malformed_query_or_chunk_raises_clear_error(self) -> None:
        with self.assertRaises(DocRetrievalGateError):
            evaluate_doc_retrieval("   ", [], self.policy)
        bad_conf = DocumentChunk("d1", "c1", "ok", float("nan"), "tenant-eu", 0.5)
        with self.assertRaises(DocRetrievalGateError):
            evaluate_doc_retrieval("ok", [bad_conf], self.policy)

    def test_boundary_ocr_confidence_exact_threshold(self) -> None:
        ok_chunk = DocumentChunk("d1", "c-ok", "policy text", 0.80, "tenant-eu", 0.5)
        low_chunk = DocumentChunk("d2", "c-low", "policy text", 0.799, "tenant-eu", 0.9)
        rep = evaluate_doc_retrieval("policy", [ok_chunk, low_chunk], self.policy)
        self.assertTrue(rep.allowed)
        self.assertEqual([c.chunk_id for c in rep.selected_chunks], ["c-ok"])
        self.assertEqual(rep.rejected_count, 1)

    def test_failing_retriever_callback_wraps_error(self) -> None:
        def _boom(_query: str):
            raise TimeoutError("vector store timeout after 2s")

        with self.assertRaises(DocRetrievalGateError) as ctx:
            evaluate_doc_retrieval("policy", [], self.policy, retriever=_boom)
        self.assertIn("vector store timeout", str(ctx.exception))

    def test_cost_budget_blocks_oversized_context(self) -> None:
        huge = DocumentChunk("d1", "c-huge", "a" * 10000, 0.95, "tenant-eu", 0.9)
        rep = evaluate_doc_retrieval("a", [huge], self.policy)
        self.assertFalse(rep.allowed)
        self.assertEqual(rep.selected_chunks, [])
        self.assertTrue(any("COST_BUDGET_EXCEEDED" in r for r in rep.reasons))

    def test_eval_suite_property_and_baseline_gain(self) -> None:
        summary = run_doc_retrieval_eval()
        self.assertEqual(summary["total"], 12)
        self.assertEqual(summary["naive_matched"], 5)
        self.assertEqual(summary["gated_matched"], 12)


if __name__ == "__main__":
    unittest.main()
