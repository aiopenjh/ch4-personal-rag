"""Personal CH4 housing-law HTTP API."""
from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse

from shared.core.config import LiveSettings, settings
from shared.core.exception_handlers import register_exception_handlers
from shared.core.exceptions import SharedException
from shared.core.logger import configure_logging, get_logger
from shared.core.schemas import APIResponse
from shared.core.vector_store import initialize_runtime
from shared.models import (AskRequest, EvaluationRequest, IndexRequest, PreviewRequest,
                           SavedRegressionRequest, SearchRequest, ToolAskRequest, UserActivityLog)
from shared.services.law import DATA, LawCorpus, LawIndex, citation, preview
from shared.services.law_tools import run_law_tools
from src.law_eval import collect_live, compare as compare_modes, read_inputs, saved_runs, score_live, summarize_mode


def _answer_chat_question(index, body, answer_question, **stopped_fields):
    result = index.screen_question(body.question, body, confirmed_lease=body.confirmed_lease)
    if result is not None:
        return {**result, **stopped_fields}
    return answer_question(index, body.resolved_question(), scope=body)


def _answer_search(index, question, *, scope):
    index.require_index()
    docs, trace = index.retrieve_for_answer(question, scope.mode, scope=scope, hyde=scope.hyde)
    answer = index.answer(question, docs, requirements=trace.get("requirements"))
    if scope.hyde:
        return {**answer, "search_experiment": {"hyde": trace["hyde"]}}
    return answer


def create_app(data_dir=None):
    @asynccontextmanager
    async def lifespan(app):
        configure_logging()
        logger = get_logger("ch4.personal")
        execution = os.getenv("CH4_EXECUTION", settings.execution)
        if execution not in {settings.execution, "live"}:
            raise RuntimeError("CH4_EXECUTION은 offline_synthetic 또는 live여야 합니다.")
        corpus = LawCorpus.load(data_dir or DATA)
        cases, golden_hash = read_inputs(corpus)
        config = None
        if execution == "live":
            from dotenv import load_dotenv
            load_dotenv(DATA.parent / ".env", override=False)
            try:
                config = LiveSettings.from_env()
            except ValueError as exc:
                raise RuntimeError(str(exc)) from None
        try:
            runtime = initialize_runtime(config) if config is not None else None
            app.state.law = LawIndex(corpus, runtime)
        except Exception as exc:
            logger.error("lifespan startup_failed component=law_runtime type=%s", type(exc).__name__)
            raise RuntimeError("CH4 개인 법령 DB·모델 초기화에 실패했습니다.") from None
        app.state.cases, app.state.golden_hash = cases, golden_hash
        logger.info("lifespan ready execution=%s backend=%s source_articles=%s chunks=%s",
                    execution, "langchain_pgvector" if runtime else "in_memory",
                    len(corpus.articles), len(corpus.documents))
        try:
            yield
        finally:
            logger.info("lifespan shutdown execution=%s", execution)

    app = FastAPI(title="CH4 개인 주거 법령 RAG", lifespan=lifespan)
    register_exception_handlers(app)

    def ok(index, data):
        return APIResponse.ok({"execution": "live" if index.runtime else settings.execution, **data})

    @app.get("/", include_in_schema=False)
    def chat_page():
        return FileResponse(Path(__file__).with_name("chat.html"), media_type="text/html")

    @app.get("/health")
    def health(request: Request) -> APIResponse[dict]:
        index = request.app.state.law
        return ok(index, {"ready": True, "backend": "langchain_pgvector" if index.runtime else "in_memory",
                          "external_calls_enabled": bool(index.runtime), "hyde_available": bool(index.runtime),
                          "as_of": index.corpus.manifest["as_of"],
                          "source_articles": len(index.corpus.articles), "total_chunks": len(index.docs),
                          "law_names": index.names})

    @app.post("/v1/chatbot/chunks/preview")
    def chunks_preview(body: PreviewRequest, request: Request) -> APIResponse[dict]:
        return ok(request.app.state.law, preview(body))

    @app.post("/v1/chatbot/documents/index")
    @app.post("/v1/laws/sync")
    def index_laws(body: IndexRequest, request: Request) -> APIResponse[dict]:
        index = request.app.state.law
        return ok(index, index.sync())

    @app.post("/v1/chatbot/ask")
    def ask(body: AskRequest, request: Request) -> APIResponse[dict]:
        index = request.app.state.law
        answer = _answer_chat_question(index, body, _answer_search)
        return ok(index, {**answer, "as_of": index.corpus.manifest["as_of"], "mode": body.mode})

    @app.post("/v1/laws/search")
    def search(body: SearchRequest, request: Request) -> APIResponse[dict]:
        index = request.app.state.law
        index.require_index()
        docs = index.retrieve(body.query, body.mode, top_k=body.top_k, scope=body)
        return ok(index, {"status": "found" if docs else "insufficient_evidence",
                          "items": [{**citation(doc), "rank": rank} for rank, doc in enumerate(docs, 1)],
                          "mode": body.mode, "model_reranked": bool(index.runtime and body.mode == "hybrid_rerank")})

    @app.post("/v1/chatbot/ask/tools")
    def ask_tools(body: ToolAskRequest, request: Request) -> APIResponse[dict]:
        index = request.app.state.law
        result = _answer_chat_question(index, body, run_law_tools, tool_calls=[])
        return ok(index, {**result, "as_of": index.corpus.manifest["as_of"]})

    @app.post("/v1/laws/activity")
    def activity(body: UserActivityLog, request: Request) -> APIResponse[dict]:
        index = request.app.state.law
        index.require_index()
        return ok(index, index.activity(body))

    @app.get("/v1/evaluations/dataset")
    def dataset(request: Request) -> APIResponse[dict]:
        index = request.app.state.law
        return ok(index, {"dataset": request.app.state.cases, "provenance": "personal_housing_law_golden",
                          "as_of": index.corpus.manifest["as_of"]})

    @app.post("/v1/evaluations/run")
    def evaluate(body: EvaluationRequest, request: Request) -> APIResponse[dict]:
        state = request.app.state
        index = state.law
        case_ids = body.question_ids
        if case_ids is not None and (len(set(case_ids)) != len(case_ids)
                                     or set(case_ids) - {case["id"] for case in state.cases}):
            raise SharedException("중복 없는 법령 골든 ID를 지정하세요.", error_code="INVALID_GOLDEN_IDS")
        selected = [row for row in state.cases if case_ids is None or row["id"] in case_ids]
        if not index.runtime and (not body.collect_only or body.source == "saved"):
            raise SharedException("RAGAS와 저장 실측 확인은 실연동 모드가 필요합니다.", status_code=503,
                                  error_code="RAGAS_NOT_CONFIGURED")
        if body.source == "saved":
            records = [row for row in saved_runs(index, state.cases, state.golden_hash)[body.mode]
                       if case_ids is None or row["id"] in case_ids]
        else:
            records = collect_live(index, selected, (body.mode,))[body.mode]
            if not body.collect_only:
                score_live(records, index.runtime)
        return ok(index, summarize_mode(records, body.mode, body.source, body.collect_only))

    @app.post("/v1/evaluations/regression")
    def regression(body: SavedRegressionRequest, request: Request) -> APIResponse[dict]:
        state = request.app.state
        index = state.law
        if not index.runtime:
            raise SharedException("실측 회귀 비교는 실연동 모드가 필요합니다.", status_code=503,
                                  error_code="RAGAS_NOT_CONFIGURED")
        measured = compare_modes(saved_runs(index, state.cases, state.golden_hash))
        delta = measured["delta"]
        return ok(index, {**measured, "provenance": "saved_housing_law_full_golden", "official_ragas": True,
                          "improvement_delta": delta, "tolerance": body.tolerance,
                          "regression_passed": all(v >= -body.tolerance for v in delta.values())
                          if measured["complete"] else None})

    return app


app = create_app()
