import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage

from shared.core.exceptions import SharedException
from shared.services.law_tools import TOOL_NAME, run_law_tools
from src.main import create_app


def call(call_id, args=None):
    return {"name": TOOL_NAME, "id": call_id, "args": args if args is not None else {"query": "주택 임대차"}}


class ToolFlowTests(unittest.TestCase):
    def setUp(self):
        self.source = Document(id="law:1", page_content="임대인에게 통지한 뒤의 해지 효력",
                               metadata={"source_url": "https://www.law.go.kr/example", "chunk_id": "law:1"})
        self.chat = Mock()
        self.bound = self.chat.bind_tools.return_value
        self.index = SimpleNamespace(runtime=SimpleNamespace(chat=self.chat), require_index=Mock(),
                                     retrieve=Mock(return_value=[self.source]),
                                     law_names={"주택임대차보호법": "주택임대차보호법"}, by_article={})
        self.messages = []

    def replies(self, *replies):
        previous = iter(replies)

        def invoke(messages):
            self.messages.append(tuple(messages))
            return next(previous)

        self.bound.invoke.side_effect = invoke

    def test_actual_tool_message_uses_requested_id_and_verified_citation(self):
        self.replies(AIMessage(content="", tool_calls=[call("call-1")]),
                     AIMessage(content='{"answer":"확인한 내용 [1]","cited_numbers":[1]}'))
        result = run_law_tools(self.index, "질문")
        tool_message = self.messages[1][-1]
        self.assertIsInstance(tool_message, ToolMessage)
        self.assertEqual(tool_message.tool_call_id, "call-1")
        self.assertEqual(json.loads(tool_message.content)["results"][0]["chunk_id"], self.source.id)
        self.assertEqual(result["tool_calls"], [{"id": "call-1", "name": TOOL_NAME, "result_count": 1}])
        self.assertEqual(result["sources"][0]["source_url"], self.source.metadata["source_url"])

    def test_empty_exact_lookup_and_no_tool_are_distinct(self):
        self.replies(AIMessage(content="", tool_calls=[call("missing", {
            "query": "정확 조회", "law_name": "주택임대차보호법", "article": "제999조의3"})]),
            AIMessage(content="근거 없는 답변을 생성하더라도 반환하지 않습니다."))
        empty = run_law_tools(self.index, "질문")
        self.assertEqual((empty["status"], empty["sources"]), ("insufficient_evidence", []))
        self.assertEqual(empty["tool_calls"][0]["result_count"], 0)
        self.assertEqual(json.loads(self.messages[-1][-1].content), {"status": "no_results", "results": []})
        self.replies(AIMessage(content="도구 없이 나온 답변"))
        skipped = run_law_tools(self.index, "인사")
        self.assertEqual((skipped["status"], skipped["tool_calls"], skipped["sources"]), ("no_tool_call", [], []))
        self.index.retrieve.assert_not_called()

    def test_non_json_tool_answer_uses_existing_structured_answer_and_same_evidence(self):
        self.replies(AIMessage(content="", tool_calls=[call("called")]),
                     AIMessage(content="형식이 맞지 않는 도구 답변"))
        repaired = {"status": "answered", "answer": "정형화한 답변 [1]", "sources": [self.source.metadata]}
        self.index.answer = Mock(return_value=repaired)
        result = run_law_tools(self.index, "임대차 질문")
        self.index.answer.assert_called_once_with("임대차 질문", [self.source])
        self.index.retrieve.assert_called_once()
        self.assertEqual(result, {**repaired, "tool_calls": [
            {"id": "called", "name": TOOL_NAME, "result_count": 1}]})

    def test_call_budget_rejects_a_third_search(self):
        self.replies(AIMessage(content="", tool_calls=[call("1"), call("2")]),
                     AIMessage(content="", tool_calls=[call("3")]))
        with self.assertRaises(SharedException) as caught:
            run_law_tools(self.index, "질문")
        self.assertEqual(caught.exception.error_code, "LAW_TOOL_CALL_LIMIT")
        self.assertEqual(self.index.retrieve.call_count, 2)

    def test_bad_source_and_search_error_are_separate_errors(self):
        self.replies(AIMessage(content="", tool_calls=[call("1")]),
                     AIMessage(content='{"answer":"다른 근거 [2]","cited_numbers":[2]}'))
        with self.assertRaises(SharedException) as bad:
            run_law_tools(self.index, "질문")
        self.assertEqual(bad.exception.error_code, "INVALID_LAW_CITATION")
        self.replies(AIMessage(content="", tool_calls=[call("4")]))
        self.index.retrieve.side_effect = RuntimeError("private detail")
        with self.assertRaises(SharedException) as failed:
            run_law_tools(self.index, "질문")
        self.assertEqual((failed.exception.status_code, failed.exception.error_code),
                         (503, "LAW_TOOL_SEARCH_FAILED"))
        self.assertNotIn("private detail", str(failed.exception))

    def test_offline_route_refuses_to_claim_a_model_tool_call(self):
        with patch.dict(os.environ, {"CH4_EXECUTION": "offline_synthetic"}):
            with TestClient(create_app()) as client:
                result = client.post("/v1/chatbot/ask/tools", json={"question": "법령 조회"})
        self.assertEqual(result.status_code, 503)
        self.assertEqual(result.json()["code"], "LAW_TOOL_NOT_CONFIGURED")
