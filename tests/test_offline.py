"""모든 네트워크 연결을 차단한 개인 ASGI/순수 로직 회귀. 공식 품질 점수가 아니다."""
import copy
import inspect
import ipaddress
import json
import socket
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from src.main import create_app
from shared.core.exceptions import SharedException
from shared.core.vector_store import get_raw_db_connection, get_vector_store, tokenize
from shared.models import (CitedAnswerOutput, KoreanProductMetadata, MetricScores,
                           PolicyDocument, RegressionRequest)
from shared.services.chatbot import PolicyIndex, generate_cited_answer
from shared.services.evaluation import METRICS, diagnose, regression
from shared.services.recommend import Catalog, weighted_rrf
from shared.services.samples import CATALOG, POLICIES

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "evidence"
CAPTURES = []
NETWORK = {"blocked_non_internal_connects": 0, "windows_internal_socketpairs": 0}


class OfflineTests(unittest.TestCase):
    def setUp(self):
        real_connect = socket.socket.connect
        def guarded_connect(sock, address):
            # Windows asyncio가 만드는 내부 socketpair만 허용. DB/API/그 밖의 연결은 차단.
            caller = inspect.currentframe().f_back.f_code.co_name
            if (caller == "_fallback_socketpair" and isinstance(address, tuple)
                    and ipaddress.ip_address(address[0]).is_loopback):
                NETWORK["windows_internal_socketpairs"] += 1
                return real_connect(sock, address)
            NETWORK["blocked_non_internal_connects"] += 1
            raise AssertionError("DB/API network forbidden")
        self.network = patch.object(socket.socket, "connect", new=guarded_connect)
        self.network.start()
        self.addCleanup(self.network.stop)
        self.app = create_app()
        self.client = TestClient(self.app, raise_server_exceptions=False)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.assertEqual(NETWORK["blocked_non_internal_connects"], 0)

    def post(self, path, value):
        response = self.client.post(path, json=value)
        CAPTURES.append({"path": path, "http_status": response.status_code, "response": response.json()})
        return response

    def test_lifespan_health_and_sample_files(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["execution"], "offline_synthetic")
        self.assertFalse(response.json()["data"]["external_calls_enabled"])
        self.assertTrue((ROOT / "data/offline_policies.json").is_file())

    def test_all_nine_required_api_paths_exist(self):
        paths = self.client.get("/openapi.json").json()["paths"]
        expected = {"/v1/chatbot/chunks/preview", "/v1/chatbot/documents/index", "/v1/chatbot/ask",
                    "/v1/recommend/catalog/sync", "/v1/recommend/search/hybrid", "/v1/recommend/personalized",
                    "/v1/evaluations/dataset", "/v1/evaluations/run", "/v1/evaluations/regression"}
        self.assertTrue(expected.issubset(paths))

    def test_422_has_standard_response_and_field_errors(self):
        response = self.post("/v1/chatbot/ask", {"question": "", "department": "상담팀"})
        value = response.json()
        self.assertEqual(response.status_code, 422)
        self.assertFalse(value["success"])
        self.assertEqual(value["code"], "REQUEST_VALIDATION_ERROR")
        self.assertIn("question", value["errors"])
        self.assertIsNone(value["data"])

    def test_business_error_is_standard(self):
        response = self.post("/v1/chatbot/documents/index", {"documents": []})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["code"], "INVALID_DOCUMENTS")

    def test_system_error_is_sanitized(self):
        with patch.object(self.app.state.services.policies, "ask", side_effect=RuntimeError("private-secret-marker")):
            response = self.post("/v1/chatbot/ask", {"question": "상담 예약", "department": "상담팀"})
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["code"], "INTERNAL_SERVER_ERROR")
        self.assertNotIn("private-secret-marker", response.text)

    def test_chunk_preview_different_sizes_and_overlap_validation(self):
        response = self.post("/v1/chatbot/chunks/preview", {"text": POLICIES[0]["text"],
                             "small_chunk_size": 40, "large_chunk_size": 100, "chunk_overlap": 10})
        data = response.json()["data"]
        self.assertGreater(data["small"]["count"], data["large"]["count"])
        self.assertEqual(self.post("/v1/chatbot/chunks/preview", {"text": "abc", "chunk_overlap": 100}).status_code, 422)

    def test_incremental_second_call_skips_all(self):
        first = self.post("/v1/chatbot/documents/index", {}).json()["data"]
        second = self.post("/v1/chatbot/documents/index", {}).json()["data"]
        self.assertGreater(first["indexed_chunks"], 0)
        self.assertEqual(second["indexed_chunks"], 0)
        self.assertEqual(second["skipped_chunks"], first["indexed_chunks"])

    def test_changed_document_removes_stale_chunks_and_metadata_change_reindexes(self):
        index = self.app.state.services.policies
        original = PolicyDocument.model_validate(POLICIES[0])
        first = index.index([original])
        changed = original.model_copy(update={"text": "[가상] 변경된 주거 상담 안내입니다.", "department": "시설팀"})
        second = index.index([changed])
        self.assertEqual(second["deleted_chunks"], first["indexed_chunks"])
        self.assertEqual(index.ask(SimpleNamespace(question="주거 상담", top_k=5,
                         department="상담팀", score_threshold=0))["sources"], [])

    def test_department_prefilter_and_only_cited_sources(self):
        self.post("/v1/chatbot/documents/index", {})
        result = self.post("/v1/chatbot/ask", {"question": "상담 예약", "department": "상담팀",
                           "score_threshold": 0}).json()["data"]
        self.assertEqual(result["status"], "answered")
        self.assertEqual(len(result["sources"]), 1)
        self.assertTrue(all(s["department"] == "상담팀" for s in result["sources"]))
        self.assertIn("[1]", result["answer"])

    def test_empty_evidence_has_no_citations(self):
        self.post("/v1/chatbot/documents/index", {})
        result = self.post("/v1/chatbot/ask", {"question": "우주 블랙홀 연구", "department": "없는 부서"}).json()["data"]
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["sources"], [])

    def test_structured_model_boundary_and_fake_citation_rejection(self):
        docs = [Document(page_content="가상 근거", metadata={"chunk_id": "SYN-A"})]
        class Model:
            def with_structured_output(self, schema):
                self.schema = schema
                return RunnableLambda(lambda value: {"answer": "가상 답변 [1]", "cited_numbers": [1]})
        model = Model()
        answer = generate_cited_answer("원질문", docs, model)
        self.assertIs(model.schema, CitedAnswerOutput)
        self.assertEqual(answer["sources"][0]["chunk_id"], "SYN-A")
        invalid = SimpleNamespace(with_structured_output=lambda schema: RunnableLambda(
            lambda value: {"answer": "모의 답변 [2]", "cited_numbers": [2]}))
        with self.assertRaises(SharedException):
            generate_cited_answer("원질문", docs, invalid)

    def test_catalog_sync_second_call_skips_samples(self):
        first = self.post("/v1/recommend/catalog/sync", {}).json()["data"]
        second = self.post("/v1/recommend/catalog/sync", {}).json()["data"]
        self.assertEqual(first["indexed_items"], 4)
        self.assertEqual(second["skipped_items"], 4)
        self.assertEqual(second["batch_sizes"], [])

    def test_1000_synthetic_records_batches_and_repeat_skip(self):
        # 알고리즘 부하 테스트일 뿐 공식 korean_products.json 1000건이 아니다.
        items = [KoreanProductMetadata.model_validate({**CATALOG[0], "product_id": f"SYN-{i:04d}",
                  "model_code": f"TEST-HOME-{i:04d}"}) for i in range(1000)]
        catalog = Catalog(get_vector_store("isolated-load-test"))
        first, second = catalog.sync(items), catalog.sync(items)
        self.assertEqual(first["batch_sizes"], [100] * 10)
        self.assertEqual(second["skipped_items"], 1000)
        self.assertEqual(second["indexed_items"], 0)

    def test_model_code_tokenization_rrf_and_prefilter(self):
        self.assertIn("16zd90sp-kr0193", tokenize("16ZD90SP-KR0193"))
        self.assertIn("16zd90sp", tokenize("16ZD90SP-KR0193"))
        self.assertEqual(weighted_rrf([["A", "B"], ["B", "C"]])[0], "B")
        self.post("/v1/recommend/catalog/sync", {})
        result = self.post("/v1/recommend/search/hybrid", {"query": "HOME-ADV-001", "max_budget": 10000,
                           "category": "상담"}).json()["data"]
        self.assertEqual(result["items"][0]["product_id"], "SYN-C01")
        self.assertTrue(all(x["price"] <= 10000 and x["category"] == "상담" for x in result["items"]))

    def test_activity_dual_query_and_rerank_are_explicit_offline(self):
        self.post("/v1/recommend/catalog/sync", {})
        result = self.post("/v1/recommend/personalized", {"question": "HOME-ADV-001 상담",
                           "recent_searches": ["예약 준비"], "clicked_product_ids": ["SYN-C01"],
                           "budget": 15000}).json()["data"]
        self.assertNotEqual(result["queries"]["keyword_query"], result["queries"]["semantic_query"])
        self.assertIn("예약 준비", result["queries"]["semantic_query"])
        self.assertEqual(result["reranker"], "offline_rule_based")
        self.assertTrue(all("\n" not in item["spec_summary"] and "예약 준비" in item["reason"] for item in result["items"]))

    def test_golden_modes_collect_without_ragas_scores(self):
        self.post("/v1/recommend/catalog/sync", {})
        dataset = self.client.get("/v1/evaluations/dataset").json()["data"]
        self.assertEqual({r["type"] for r in dataset["dataset"]}, {"exact_keyword", "single_hop", "multi_hop"})
        self.assertFalse(dataset["official_catalog_verified"])
        for mode in ["vector_only", "hybrid_rerank"]:
            result = self.post("/v1/evaluations/run", {"mode": mode}).json()["data"]
            self.assertEqual(len(result["records"]), 4)
            self.assertTrue(all(value is None for value in result["metrics"].values()))
            self.assertEqual(set(result["metrics"]), set(METRICS))
            self.assertEqual(result["evaluation_status"], "not_measured")

    def test_actual_evaluation_and_db_calls_are_blocked(self):
        response = self.post("/v1/evaluations/run", {"collect_only": False})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["code"], "RAGAS_NOT_CONFIGURED")
        with self.assertRaises(SharedException):
            get_raw_db_connection()

    def test_regression_diagnosis_does_not_force_pass(self):
        base = dict.fromkeys(METRICS, 0.5)
        better = dict.fromkeys(METRICS, 0.8)
        request = {"baseline": base, "improved": better, "provenance": "synthetic_local_test"}
        result = self.post("/v1/evaluations/regression", request).json()["data"]
        self.assertTrue(result["regression_passed"])
        self.assertFalse(result["official_ragas"])
        worse = {**better, "faithfulness": 0.2}
        request["improved"] = worse
        result = self.post("/v1/evaluations/regression", request).json()["data"]
        self.assertFalse(result["regression_passed"])
        self.assertIn("UNSUPPORTED_CLAIM", {d["type"] for d in result["diagnostics"]})
        self.assertIn("RETRIEVAL_FAILURE", {d["type"] for d in diagnose(base)})

    def test_metrics_missing_and_nan_are_rejected(self):
        response = self.post("/v1/evaluations/regression", {"baseline": {}, "improved": {},
                             "provenance": "synthetic_local_test"})
        self.assertEqual(response.status_code, 422)
        with self.assertRaises(ValueError):
            MetricScores.model_validate(dict.fromkeys(METRICS, float("nan")))

    def test_sessions_are_isolated(self):
        self.post("/v1/recommend/catalog/sync", {})
        with TestClient(create_app()) as other:
            result = other.post("/v1/recommend/search/hybrid", json={"query": "HOME-ADV-001"}).json()["data"]
        self.assertEqual(result["items"], [])


if __name__ == "__main__":
    EVIDENCE.mkdir(exist_ok=True)
    stream = __import__("io").StringIO()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(OfflineTests))
    (EVIDENCE / "offline_tests.txt").write_text(stream.getvalue(), encoding="utf-8")
    (EVIDENCE / "api_captures.json").write_text(json.dumps(CAPTURES, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {"tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
               "network": NETWORK, "actual_external_calls": 0,
               "official_ragas": False, "official_1000_products": False, "synthetic_load_records": 1000}
    (EVIDENCE / "offline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(stream.getvalue())
    print(json.dumps(summary))
    raise SystemExit(not result.wasSuccessful())
