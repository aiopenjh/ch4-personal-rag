from contextlib import nullcontext
from hashlib import sha256
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from shared.core.exceptions import SharedException
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from shared.models import (ActivityMatch, ActivityRanking, AnswerPart, AnswerPlan, CitedAnswerOutput,
                           EvidenceRanking, GroundedAnswer, LawQuestionRoute, SearchScope)
from shared.services.law import CONFIRM_SUBJECT, LawCorpus, LawIndex
from src.law_eval import compare, read_inputs
from src.main import create_app


class LawSyncBatchTests(unittest.TestCase):
    def setUp(self):
        self.index = LawIndex.__new__(LawIndex)
        self.index.collection = "current_collection"
        self.index.fingerprint = "current-fingerprint"
        self.index.docs = {
            "current:1": Document(page_content="유지한 본문", metadata={"source_url": "https://www.law.go.kr/new"}),
            "current:2": Document(page_content="수정한 본문"),
        }
        self.index.runtime = SimpleNamespace(embeddings=Mock())
        self.index.store = Mock()
        self.conn = Mock()
        self.profile = {"class": "test:Embeddings", "model": "test", "dimensions": 2}
        digest = sha256("유지한 본문".encode()).hexdigest()
        wrong_digest = sha256("수정한 본문".encode()).hexdigest()
        self.conn.execute.return_value = [(digest, "유지한 본문", "[1.0,0.0]"),
                                          (wrong_digest, "다른 본문", "[1.0,0.0]")]

    def test_reuses_only_exact_input_and_writes_current_metadata(self):
        embed = self.index.runtime.embeddings.embed_documents
        embed.return_value = [[0.0, 1.0]]
        self.assertEqual(self.index._sync_live_batch(self.conn, list(self.index.docs), self.profile), 1)
        embed.assert_called_once_with(["수정한 본문"])
        args, kwargs = self.index.store.add_embeddings.call_args
        self.assertEqual(args, (["유지한 본문", "수정한 본문"], [[1.0, 0.0], [0.0, 1.0]]))
        self.assertEqual(kwargs["ids"], ["current_collection:current:1", "current_collection:current:2"])
        self.assertEqual(kwargs["metadatas"][0], {
            "source_url": "https://www.law.go.kr/new", "fingerprint": "current-fingerprint",
            "embedding_input_sha256": sha256("유지한 본문".encode()).hexdigest(),
        })

    def test_invalid_embedding_never_writes_batch(self):
        embed = self.index.runtime.embeddings.embed_documents
        for invalid in ([], [[1.0]], [[float("nan"), 1.0]]):
            with self.subTest(invalid=invalid):
                embed.return_value = invalid
                with self.assertRaises(SharedException) as error:
                    self.index._sync_live_batch(self.conn, list(self.index.docs), self.profile)
                self.assertEqual(error.exception.error_code, "INVALID_LAW_INDEX_EMBEDDING")
                self.index.store.add_embeddings.assert_not_called()

    def test_existing_collection_with_different_profile_is_not_written(self):
        self.index.ids = tuple(self.index.docs)
        self.index.runtime.config = SimpleNamespace(embedding_class="other:Embeddings", embedding_model="test")
        self.index.runtime.dimensions = 2
        self.index.runtime.connect = Mock(return_value=nullcontext(self.conn))
        self.conn.execute.return_value = Mock(fetchone=Mock(return_value=(self.profile, True)))
        with patch.object(self.index, "_indexed", return_value={"current:1"}):
            with self.assertRaises(SharedException) as error:
                self.index._sync_live()
        self.index.runtime.connect.assert_called_once()
        self.assertEqual(error.exception.error_code, "LAW_EMBEDDING_PROFILE_MISMATCH")
        self.index.runtime.embeddings.embed_documents.assert_not_called()
        self.index.store.add_embeddings.assert_not_called()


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
        self.assertEqual((first["embedded_chunks"], first["reused_chunks"]), (1241, 0))
        self.assertEqual(first["embedding_batch_sizes"], first["batch_sizes"])
        self.assertEqual((second["indexed_chunks"], second["skipped_chunks"]), (0, 1241))
        self.assertEqual((second["embedded_chunks"], second["reused_chunks"]), (0, 0))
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
        self.assertNotIn("search_experiment", result.json()["data"])

    def test_hyde_is_opt_in_live_vector_input_only(self):
        index = self.client.app.state.law
        question = "주택임대차보호법 제2조의 적용 범위는 무엇인가요?"
        marker = "검색에만 쓰이는 가설 문단"
        doc_id = index.by_article[("주택임대차보호법", "제2조")][0]
        seen_prompts = []

        def draft(prompt):
            seen_prompts.append(prompt.to_string())
            return AIMessage(content=marker)

        structured = (
            LawQuestionRoute(route="proceed"),
            AnswerPlan(requirements=[{"requirement": "적용 범위", "search_query": "임대차 적용 범위"}]),
            EvidenceRanking(matches=[{"requirement_number": 1, "candidate_numbers": [1]}]),
            GroundedAnswer(parts=[AnswerPart(requirement_number=1, text="주거용 건물에 적용합니다.", cited_numbers=[1])]),
        )
        runtime = SimpleNamespace(chat=RunnableLambda(draft))
        with (patch.object(index, "runtime", runtime), patch.object(index, "_indexed", return_value=set(index.docs)),
              patch.object(index, "_dense", return_value=[doc_id]) as dense,
              patch.object(index, "_lexical", wraps=index._lexical) as bm25,
              patch.object(index, "_structured", side_effect=structured) as model):
            response = self.client.post("/v1/chatbot/ask", json={"question": question, "hyde": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(seen_prompts), 1)
        self.assertIn(question, seen_prompts[0])
        self.assertNotIn(index.docs[doc_id].page_content, seen_prompts[0])
        self.assertEqual(dense.call_args.args[0], marker)
        self.assertEqual(bm25.call_args_list[0].args[0], question)
        for call in model.call_args_list:
            self.assertEqual(call.args[2]["question"], question)
            self.assertNotIn(marker, repr(call.args[2]))
        result = response.json()["data"]
        self.assertEqual(result["search_experiment"], {"hyde": "applied"})
        self.assertEqual(result["sources"][0]["chunk_id"], doc_id)
        self.assertNotIn(marker, response.text)

    def test_hyde_generation_failure_falls_back_and_offline_rejects(self):
        question = "법령 질문"
        index = self.client.app.state.law
        rejected = self.client.post("/v1/chatbot/ask", json={"question": question, "hyde": True})
        self.assertEqual((rejected.status_code, rejected.json()["code"]), (503, "HYDE_REQUIRES_LIVE"))

        def failed_draft(_prompt):
            raise RuntimeError("내부 실패")

        for draft in (failed_draft, lambda _: AIMessage(content=" ")):
            with self.subTest(draft=draft):
                with (patch.object(index, "runtime", SimpleNamespace(chat=RunnableLambda(draft))),
                      patch.object(index, "_indexed", return_value=set(index.docs)),
                      patch.object(index, "_structured", return_value=LawQuestionRoute(route="proceed")),
                      patch.object(index, "_dense", return_value=[]) as dense):
                    response = self.client.post("/v1/chatbot/ask", json={
                        "question": question, "hyde": True, "mode": "vector_only"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(dense.call_args.args[0], question)
                self.assertEqual(response.json()["data"]["search_experiment"], {"hyde": "fallback"})
                self.assertEqual(response.json()["data"]["sources"], [])
                self.assertNotIn("내부 실패", response.text)

    def test_live_question_gate_is_shared_by_chat_paths(self):
        index = self.client.app.state.law
        cases = (
            ("전세가 묵시적으로 갱신됐는데 중간에 나가려면 어떻게 해?", "proceed"),
            ("전세가 묵시적으로 갱신됬는데 중간에 나가려면 어떻게 해?", "proceed"),
            ("그게 묵시적으로 갱신됐는데 중간에 나가려면 어떻게 해?", "needs_clarification"),
            ("바이올린 활을 보관하는 방법 알려 줘.", "out_of_scope"),
        )
        citation = {"article": "제6조의2", "source_url": "https://www.law.go.kr/example"}
        result = {"status": "answered", "answer": "공식 조문 답변 [1]", "sources": [citation]}
        for path, options in (("/v1/chatbot/ask", {}), ("/v1/chatbot/ask", {"hyde": True}),
                              ("/v1/chatbot/ask/tools", {})):
            for question, route in cases:
                with self.subTest(path=path, options=options, route=route):
                    chat = Mock()
                    decide = chat.with_structured_output.return_value.invoke
                    decide.return_value = {"route": route}
                    with (patch.object(index, "runtime", SimpleNamespace(chat=chat)),
                          patch.object(index, "require_index") as check_index,
                          patch.object(index, "retrieve_for_answer", return_value=([], {"hyde": "applied"})) as search,
                          patch.object(index, "answer", return_value=result) as answer,
                          patch("src.main.run_law_tools", return_value={**result, "tool_calls": [{"id": "1"}]}) as tools):
                        response = self.client.post(path, json={"question": question, "min_similarity": 0, **options})
                    self.assertEqual(response.status_code, 200)
                    chat.with_structured_output.assert_called_once_with(LawQuestionRoute)
                    self.assertIn(question, decide.call_args.args[0][-1][1])
                    data = response.json()["data"]
                    if route == "proceed":
                        self.assertEqual((data["status"], data["sources"]), ("answered", [citation]))
                        if path.endswith("/tools"):
                            self.assertEqual(tools.call_args.args[1], question)
                            search.assert_not_called()
                        else:
                            self.assertEqual(search.call_args.args[0], question)
                            self.assertEqual(search.call_args.kwargs["hyde"], options.get("hyde", False))
                            self.assertEqual(answer.call_args.args[0], question)
                    else:
                        status = "needs_clarification" if route == "needs_clarification" else "insufficient_evidence"
                        self.assertEqual((data["status"], data["sources"]), (status, []))
                        if route == "needs_clarification":
                            self.assertEqual(data["answer"], CONFIRM_SUBJECT)
                        self.assertNotIn("search_experiment", data)
                        check_index.assert_not_called()
                        search.assert_not_called()
                        answer.assert_not_called()
                        tools.assert_not_called()

    def test_question_gate_model_failure_stays_an_error(self):
        index = self.client.app.state.law
        chat = Mock()
        chat.with_structured_output.return_value.invoke.side_effect = RuntimeError("private detail")
        with (patch.object(index, "runtime", SimpleNamespace(chat=chat)),
              patch.object(index, "retrieve_for_answer") as search, patch("src.main.run_law_tools") as tools):
            for path in ("/v1/chatbot/ask", "/v1/chatbot/ask/tools"):
                response = self.client.post(path, json={"question": "계약갱신이 궁금합니다."})
                self.assertEqual((response.status_code, response.json()["code"]), (502, "LAW_QUESTION_ROUTE_FAILED"))
                self.assertNotIn("private detail", response.text)
        search.assert_not_called()
        tools.assert_not_called()

    def test_confirmed_lease_resolves_only_that_request_in_both_chat_routes(self):
        index = self.client.app.state.law
        question = "그게 묵시적으로 갱신됐는데 중간에 나가려면 어떻게 해?"
        result = {"status": "answered", "answer": "공식 조문 답변 [1]", "sources": []}
        filters = {"law_name": "주택임대차보호법", "snapshot": "2026-11-28", "min_similarity": 0.35}
        for path, options, lease in (("/v1/chatbot/ask", {}, "전세"), ("/v1/chatbot/ask", {"hyde": True}, "월세"),
                                     ("/v1/chatbot/ask/tools", {}, "월세")):
            with self.subTest(path=path, options=options, lease=lease):
                with (patch.object(index, "runtime", object()),
                      patch.object(index, "_structured", side_effect=(
                          LawQuestionRoute(route="proceed"), LawQuestionRoute(route="needs_clarification"),
                      )) as classify, patch.object(index, "require_index"),
                      patch.object(index, "retrieve_for_answer", return_value=([], {"hyde": "applied"})) as search,
                      patch.object(index, "answer", return_value=result) as answer,
                      patch("src.main.run_law_tools", return_value=result) as tools):
                    confirmed = self.client.post(path, json={
                        "question": question, "confirmed_lease": lease, **filters, **options,
                    })
                    standalone = self.client.post(path, json={"question": question, **options})
                    invalid = self.client.post(path, json={
                        "question": question, "confirmed_lease": "기타", **options,
                    })
                self.assertEqual(confirmed.json()["data"]["status"], "answered")
                self.assertEqual(standalone.json()["data"]["status"], "needs_clarification")
                self.assertEqual(invalid.status_code, 422)
                self.assertEqual(classify.call_args_list[0].args[2], {
                    "question": question, "confirmed_lease": lease,
                })
                self.assertEqual(classify.call_args_list[1].args[2], {"question": question})
                routed = tools.call_args if path.endswith("/tools") else search.call_args
                resolved = routed.args[1] if path.endswith("/tools") else routed.args[0]
                self.assertEqual(routed.kwargs["scope"].model_dump(mode="json", include=set(filters)), filters)
                self.assertIn(f"{lease} 임대차계약", resolved)
                self.assertTrue(resolved.endswith(question))
                if not path.endswith("/tools"):
                    self.assertEqual(answer.call_args.args[0], resolved)

    def test_scope_and_threshold_apply_to_hybrid_results(self):
        query = "주택임대차보호법 제6조의2"
        scoped = self.client.post("/v1/laws/search", json={
            "query": query, "law_name": "주거급여법", "snapshot": "2026-11-28"})
        self.assertEqual(scoped.status_code, 200)
        self.assertTrue(scoped.json()["data"]["items"])
        self.assertEqual({row["law_name"] for row in scoped.json()["data"]["items"]}, {"주거급여법"})
        filtered = self.client.post("/v1/laws/search", json={"query": query, "min_similarity": 1})
        self.assertEqual(filtered.json()["data"]["status"], "insufficient_evidence")
        self.assertEqual(filtered.json()["data"]["items"], [])
        unknown = self.client.post("/v1/laws/search", json={"query": query, "snapshot": "2020-01-01"})
        self.assertEqual((unknown.status_code, unknown.json()["code"]), (422, "LAW_SNAPSHOT_UNAVAILABLE"))

    def test_chat_page_and_keyless_activity(self):
        page = self.client.get("/")
        self.assertIn("text/html", page.headers["content-type"])
        self.assertIn("/v1/chatbot/ask/tools", page.text)
        recent = "주택임대차보호법의 임차인 계약해지"
        result = self.client.post("/v1/laws/activity", json={
            "question": "주택임대차보호법 제6조의2", "recent_questions": [recent]})
        self.assertEqual(result.status_code, 200)
        items = result.json()["data"]["items"]
        self.assertTrue(items[0]["evidence_line"])
        self.assertEqual(items[0]["related_question"], recent)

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

    def test_explicit_delegation_uses_verified_child_article(self):
        keys = self.index.by_article[("민간임대주택에 관한 특별법", "제7조")]
        links = self.index._linked_evidence(keys)
        child = self.index.by_article[("민간임대주택에 관한 특별법 시행령", "제6조")]
        self.assertTrue(set(links) & set(child))

    def test_partial_answer_keeps_only_verified_sources_and_names_missing_requirement(self):
        source = self.corpus.documents[self.index.by_article[("주거급여법", "제8조")][0]]
        supported = AnswerPart(requirement_number=1, text="소유 주택에 거주하는 사람에게 지급합니다.",
                               cited_numbers=[1])
        with patch.object(self.index, "_structured", return_value=GroundedAnswer(parts=[supported])):
            out = self.index.answer("질문", [source], requirements=["지급 대상", "전국 공통 수리 단가"])
        self.assertEqual(out["status"], "partial_evidence")
        self.assertEqual(out["missing_requirements"], ["전국 공통 수리 단가"])
        self.assertEqual([s["chunk_id"] for s in out["sources"]], [source.id])

    def test_unanswered_and_out_of_range_citation(self):
        source = next(iter(self.corpus.documents.values()))
        with patch.object(self.index, "_structured", return_value=GroundedAnswer(parts=[])):
            out = self.index.answer("질문", [source], requirements=["근거 없는 요청"])
        self.assertEqual((out["status"], out["sources"]), ("insufficient_evidence", []))
        unconfirmed = AnswerPart(requirement_number=1, text="제시된 조문에는 계좌번호가 지정되어 있지 않습니다.",
                                 cited_numbers=[1])
        with patch.object(self.index, "_structured", return_value=GroundedAnswer(parts=[unconfirmed])):
            out = self.index.answer("질문", [source], requirements=["근거 없는 요청"])
        self.assertEqual((out["status"], out["sources"]), ("insufficient_evidence", []))
        invalid = AnswerPart(requirement_number=1, text="범위 밖 근거입니다.", cited_numbers=[2])
        with patch.object(self.index, "_structured", return_value=GroundedAnswer(parts=[invalid])):
            with self.assertRaises(SharedException) as raised:
                self.index.answer("질문", [source], requirements=["항목"])
        self.assertEqual(raised.exception.error_code, "INVALID_LAW_CITATION")

    def test_vector_control_does_not_use_requirement_planner(self):
        source = next(iter(self.corpus.documents))
        with patch.object(self.index, "answer_evidence") as planner:
            docs, trace = self.index.retrieve_for_answer("질문", "vector_only", dense=[source])
        planner.assert_not_called()
        self.assertEqual(([doc.id for doc in docs], trace), ([source], {}))

    def test_postgres_scope_is_sent_before_cosine_distance_filter(self):
        name = "주택임대차보호법"
        keys = self.index.by_article[(name, "제6조의2")] + self.index.by_article[(name, "제1조")]
        original = [self.index.docs[key] for key in keys]
        stored = [Document(id=f"{self.index.collection}:{d.id}", page_content=d.page_content,
                           metadata={**d.metadata, "fingerprint": self.index.fingerprint}) for d in original]
        scope = SearchScope(law_name=name, snapshot="2026-11-28", min_similarity=0.5)
        with patch.object(self.index.store, "similarity_search_with_score",
                          return_value=list(zip(stored, (0.2, 0.7)))) as search:
            self.assertEqual(self.index._dense("질문", scope), keys[:1])
        self.assertEqual(search.call_args.kwargs["filter"],
                         {"fingerprint": self.index.fingerprint, "law_name": name})

    def test_search_accepts_verified_input_hash_and_rejects_mismatch(self):
        canonical = next(iter(self.index.docs.values()))
        stored = Document(id=f"{self.index.collection}:{canonical.id}", page_content=canonical.page_content,
                          metadata={**canonical.metadata, "fingerprint": self.index.fingerprint,
                                    "embedding_input_sha256": sha256(canonical.page_content.encode()).hexdigest()})
        with patch.object(self.index.store, "similarity_search_with_score", return_value=[(stored, 0.2)]):
            self.assertEqual(self.index._dense("질문"), [canonical.id])
            stored.metadata["embedding_input_sha256"] = "wrong"
            with self.assertRaises(SharedException) as error:
                self.index._dense("질문")
        self.assertEqual(error.exception.error_code, "LAW_SOURCE_MISMATCH")

    def test_activity_rejects_excerpt_not_in_official_chunk(self):
        doc = next(iter(self.index.docs.values()))
        fake = ActivityMatch(candidate_number=1, question_number=1, reason="이전 질문 관련",
                             evidence_line="실제로 존재하지 않는 임의 문장입니다.")
        with patch.object(self.index, "_structured", return_value=ActivityRanking(matches=[fake])):
            with self.assertRaises(SharedException) as raised:
                self.index.activity_evidence("질문", ["이전 질문"], [doc])
        self.assertEqual(raised.exception.error_code, "INVALID_LAW_ACTIVITY_EVIDENCE")

    def test_activity_uses_unique_official_chunk_when_model_swaps_candidates(self):
        question = "절차에 맞는 법령을 찾아주세요."
        history = ["계약 신고 기한이 궁금합니다."]
        docs = [Document(id="first", page_content="계약 종료 효력의 근거가 있는 조문입니다.", metadata={"chunk_id": "first"}),
                Document(id="second", page_content="계약 체결일부터 30일 이내에 신고한다.", metadata={"chunk_id": "second"})]
        selection = ActivityRanking(matches=[
            ActivityMatch(candidate_number=1, question_number=1, reason="계약 신고 기한",
                          evidence_line=docs[1].page_content),
            ActivityMatch(candidate_number=2, question_number=0, reason="계약 종료 효력",
                          evidence_line=docs[0].page_content),
            ActivityMatch(candidate_number=2, question_number=0, reason="중복 추천",
                          evidence_line=docs[1].page_content),
        ])
        with patch.object(self.index, "_structured", return_value=selection):
            items = self.index.activity_evidence(question, history, docs)
        self.assertEqual([(item["chunk_id"], item["related_question"], item["evidence_line"]) for item in items],
                         [("second", history[0], docs[1].page_content), ("first", question, docs[0].page_content)])

    def test_activity_rejects_mismatched_number_when_excerpt_is_ambiguous(self):
        excerpt = "공식 후보에 반복되는 문장입니다."
        docs = [Document(id="other", page_content="해당 문장이 없는 첫 후보입니다."),
                Document(id="one", page_content=excerpt), Document(id="two", page_content=f"제2조 {excerpt}")]
        selection = ActivityRanking(matches=[ActivityMatch(candidate_number=1, question_number=0,
                                                            reason="질문과 관련됨", evidence_line=excerpt)])
        with patch.object(self.index, "_structured", return_value=selection):
            with self.assertRaises(SharedException) as error:
                self.index.activity_evidence("질문", [], docs)
        self.assertEqual(error.exception.error_code, "INVALID_LAW_ACTIVITY_EVIDENCE")


if __name__ == "__main__":
    unittest.main()
