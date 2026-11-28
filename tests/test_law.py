import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from shared.core.exceptions import SharedException
from shared.models import CitedAnswerOutput
from shared.services.law import LawCorpus, LawIndex
from src.law_eval import compare, read_inputs
from src.main import create_app


class LawApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.environment = patch.dict(os.environ, {"CH4_EXECUTION": "offline_synthetic"})
        cls.environment.start()
        cls.addClassCleanup(cls.environment.stop)
        cls.client = cls.enterClassContext(TestClient(create_app()))
        cls.before_sync = cls.client.post("/v1/laws/search", json={"query": "주택임대차보호법 제2조"})
        cls.first = cls.client.post("/v1/laws/sync", json={})
        cls.second = cls.client.post("/v1/chatbot/documents/index", json={})

    def test_fixed_public_corpus_and_distinct_counts(self):
        self.assertEqual(self.before_sync.status_code, 409)
        first = self.first.json()["data"]
        second = self.second.json()["data"]
        self.assertEqual((first["statutes"], first["source_articles"], first["total_chunks"]), (17, 992, 1241))
        self.assertEqual(first["indexed_chunks"], 1241)
        self.assertEqual(first["batch_sizes"], [100] * 12 + [41])
        self.assertEqual((second["indexed_chunks"], second["skipped_chunks"]), (0, 1241))
        self.assertEqual(self.client.post("/v1/laws/sync", json={"documents": []}).status_code, 422)

    def test_exact_law_and_article(self):
        for name, article in (("주택임대차보호법", "제6조의2"), ("주택임대차보호법 시행령", "제7조")):
            result = self.client.post("/v1/laws/search", json={"query": f"{name} {article}"})
            self.assertEqual(result.status_code, 200)
            top = result.json()["data"]["items"][0]
            self.assertEqual((top["law_name"], top["article"], top["rank"]), (name, article, 1))
            self.assertIn("law.go.kr/LSW/lsInfoR.do", top["source_url"])
            self.assertNotIn("fingerprint", top)

    def test_preview_and_validation(self):
        body = {"text": "임대차 계약은 주거 법령을 참고합니다.\n\n" * 60}
        result = self.client.post("/v1/chatbot/chunks/preview", json=body)
        self.assertEqual(result.status_code, 200)
        data = result.json()["data"]
        self.assertGreater(data["small"]["count"], data["large"]["count"])
        invalid = self.client.post("/v1/chatbot/ask", json={"question": ""})
        self.assertEqual(invalid.status_code, 422)
        self.assertIn("question", invalid.json()["errors"])

    def test_offline_answer_is_explicitly_only_preview(self):
        result = self.client.post("/v1/chatbot/ask", json={"question": "주택임대차보호법 제2조"})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["data"]["status"], "offline_preview")
        self.assertEqual(result.json()["data"]["sources"], [])

    def test_offline_golden_and_real_metrics_are_distinct(self):
        cases = self.client.get("/v1/evaluations/dataset").json()["data"]["dataset"]
        self.assertEqual(len(cases), 9)
        result = self.client.post("/v1/evaluations/run", json={
            "source": "fresh", "question_ids": ["LAW-01"], "mode": "hybrid_rerank"})
        self.assertEqual(result.status_code, 200)
        data = result.json()["data"]
        self.assertEqual(data["retrieval"], {"hit_at_5": 1, "full_evidence_at_5": 1})
        self.assertTrue(all(x is None for x in data["metrics"].values()))
        self.assertEqual(self.client.post("/v1/evaluations/run", json={"collect_only": False}).status_code, 503)
        self.assertEqual(self.client.post("/v1/evaluations/regression", json={}).status_code, 503)


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = LawCorpus.load()
        cls.index = LawIndex(cls.corpus)
        cls.index.runtime = object()

    def test_golden_anchors_and_unique_text(self):
        cases, digest = read_inputs(self.corpus)
        self.assertEqual(len(cases), 9)
        self.assertEqual(len(digest), 64)
        self.assertEqual(len({row["text"] for row in self.corpus.articles.values()}), 992)

    def test_invalid_and_valid_model_citations(self):
        doc = next(iter(self.corpus.documents.values()))
        with patch.object(self.index, "_structured", return_value=CitedAnswerOutput(answer="정보 [2]", cited_numbers=[2])):
            with self.assertRaises(SharedException) as raised:
                self.index.answer("질문", [doc])
            self.assertEqual(raised.exception.error_code, "INVALID_LAW_CITATION")
        with patch.object(self.index, "_structured", return_value=CitedAnswerOutput(answer="정보 [1]", cited_numbers=[1])):
            self.assertEqual(self.index.answer("질문", [doc])["sources"][0]["chunk_id"], doc.id)

    def test_read_comparison_does_not_fill_missing_scores(self):
        base = {"id": "LAW-SEAM", "metrics": {"context_precision": 0.6, "context_recall": 0.8,
                                           "faithfulness": 0.8, "answer_relevancy": 0.7}}
        improved = {**base, "metrics": {**base["metrics"], "faithfulness": None}}
        out = compare({"vector_only": [base], "hybrid_rerank": [improved]})
        self.assertFalse(out["complete"])
        self.assertIsNone(out["regression_passed"])
        self.assertIsNone(out["delta"]["faithfulness"])


if __name__ == "__main__":
    unittest.main()
