"""CH4 app with an offline default and an opt-in personal runtime."""
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI

from shared.core.config import LiveSettings, settings
from shared.core.exceptions import SharedException
from shared.core.exception_handlers import register_exception_handlers
from shared.core.logger import configure_logging, get_logger
from shared.core.schemas import APIResponse
from shared.core.vector_store import get_vector_store, initialize_runtime
from shared.models import (AskRequest, CatalogRequest, EvaluationRequest, IndexRequest,
                           KoreanProductMetadata, PolicyDocument, PreviewRequest, RegressionRequest,
                           SavedRegressionRequest, SearchRequest, UserActivityLog)
from shared.services.chatbot import PgPolicyIndex, PolicyIndex, preview
from shared.services.evaluation import collect, regression
from shared.services.recommend import Catalog, PgCatalog
from shared.services.samples import prepare_samples
from src.catalog_eval import (collect_live, compare as compare_real, read_inputs, read_products,
                              saved_runs, score_live, summarize_mode)

ROOT = Path(__file__).resolve().parents[1]


def create_app(data_dir: Path | None = None):
    data_dir = data_dir or ROOT / "data"

    @asynccontextmanager
    async def lifespan(app):
        configure_logging()
        logger = get_logger("ch4.personal")
        execution = os.getenv("CH4_EXECUTION", settings.execution)
        if execution not in {settings.execution, "live"}:
            raise RuntimeError("CH4_EXECUTION은 offline_synthetic 또는 live여야 합니다.")
        runtime = None
        if execution == "live":
            try:
                runtime = initialize_runtime(LiveSettings.from_env())
            except Exception as exc:
                logger.error("lifespan startup_failed component=personal_runtime type=%s", type(exc).__name__)
                raise RuntimeError("CH4 전용 DB 및 로컬 모델 설정 초기화에 실패했습니다.") from None
        prepare_samples(data_dir)
        app.state.services = SimpleNamespace(
            policies=PgPolicyIndex(get_vector_store("ch4_personal_policy_v1", runtime), runtime)
            if runtime else PolicyIndex(get_vector_store(settings.chatbot_collection)),
            catalog=PgCatalog(runtime, read_products()) if runtime else Catalog(get_vector_store(settings.recommend_collection)))
        app.state.data_dir = data_dir
        app.state.runtime = runtime
        logger.info("lifespan ready execution=%s backend=%s embeddings_ready=%s chat_ready=%s", execution,
                    "langchain_pgvector" if runtime else "in_memory", bool(runtime), bool(runtime))
        try:
            yield
        finally:
            logger.info("lifespan shutdown execution=%s", execution)

    app = FastAPI(title="CH4 개인 RAG", lifespan=lifespan)
    register_exception_handlers(app)

    def ok(data, *, live=False):
        return APIResponse.ok({"execution": "live" if live else settings.execution, **data})

    def read_sample(name):
        return json.loads((app.state.data_dir / name).read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> APIResponse[dict]:
        if app.state.runtime:
            return APIResponse.ok({"execution": "live", "ready": True, "backend": "langchain_pgvector",
                                   "external_calls_enabled": True, "embedding_dimensions": app.state.runtime.dimensions})
        return ok({"ready": True, "backend": "in_memory", "external_calls_enabled": False})

    @app.post("/v1/chatbot/chunks/preview")
    def chunks_preview(request: PreviewRequest) -> APIResponse[dict]:
        return ok(preview(request), live=app.state.runtime is not None)

    @app.post("/v1/chatbot/documents/index")
    def documents_index(request: IndexRequest) -> APIResponse[dict]:
        docs = request.documents
        if docs is None:
            docs = [PolicyDocument.model_validate(row) for row in read_sample("offline_policies.json")]
        return ok(app.state.services.policies.index(docs), live=app.state.runtime is not None)

    @app.post("/v1/chatbot/ask")
    def ask(request: AskRequest) -> APIResponse[dict]:
        return ok(app.state.services.policies.ask(request), live=app.state.runtime is not None)

    @app.post("/v1/recommend/catalog/sync")
    def catalog_sync(request: CatalogRequest) -> APIResponse[dict]:
        if app.state.runtime:
            if request.items is not None:
                raise SharedException("실연동 색인은 저장소에 고정된 공식 상품만 받습니다.",
                                      error_code="OFFICIAL_CATALOG_ONLY")
            return ok(app.state.services.catalog.sync(), live=True)
        items = request.items
        if items is None:
            items = [KoreanProductMetadata.model_validate(row) for row in read_sample("offline_catalog.json")]
        return ok(app.state.services.catalog.sync(items))

    @app.post("/v1/recommend/search/hybrid")
    def hybrid(request: SearchRequest) -> APIResponse[dict]:
        items = app.state.services.catalog.search(request.query, category=request.category,
                                                  budget=request.max_budget, k=request.top_k)
        if app.state.runtime:
            return ok({"items": [dict(item.model_dump(), rank=i) for i, item in enumerate(items, 1)],
                       "embedding": "semantic"}, live=True)
        return ok({"items": [item.model_dump() for item in items], "embedding": "offline_hash_128"})

    @app.post("/v1/recommend/personalized")
    def personalized(request: UserActivityLog) -> APIResponse[dict]:
        return ok(app.state.services.catalog.personalized(request), live=app.state.runtime is not None)

    @app.get("/v1/evaluations/dataset")
    def dataset() -> APIResponse[dict]:
        if app.state.runtime:
            _, golden = read_inputs()
            return ok({"dataset": golden, "provenance": "official_catalog_golden_qa",
                       "official_catalog_verified": True}, live=True)
        return ok({"dataset": read_sample("offline_golden_qa.json"), "provenance": "synthetic_local_fixture",
                   "official_catalog_verified": False})

    @app.post("/v1/evaluations/run")
    def evaluate(request: EvaluationRequest) -> APIResponse[dict]:
        runtime = app.state.runtime
        if runtime:
            products, golden = read_inputs()
            case_ids = request.question_ids
            if case_ids is not None:
                pool = {case["id"] for case in golden}
                if len(set(case_ids)) != len(case_ids) or set(case_ids) - pool:
                    raise SharedException("중복 없는 공식 평가 질문 ID를 지정하세요.", error_code="INVALID_GOLDEN_IDS")
            if request.source == "saved":
                records = [row for row in saved_runs(products, golden)[request.mode]
                           if case_ids is None or row["id"] in case_ids]
            else:
                selected = [case for case in golden if case_ids is None or case["id"] in case_ids]
                records = collect_live(products, selected, runtime, (request.mode,))[request.mode]
                if not request.collect_only:
                    score_live(records, runtime)
            return ok(summarize_mode(records, request.mode, request.source, request.collect_only), live=True)
        if request.source == "fresh" or request.question_ids is not None:
            raise SharedException("실연동 모드가 필요합니다.", status_code=503, error_code="RAGAS_NOT_CONFIGURED")
        return ok(collect(app.state.services.catalog, read_sample("offline_golden_qa.json"),
                          request.mode, request.collect_only))

    @app.post("/v1/evaluations/regression")
    def compare(request: RegressionRequest | SavedRegressionRequest) -> APIResponse[dict]:
        if app.state.runtime:
            if not isinstance(request, SavedRegressionRequest):
                raise SharedException("실연동 회귀는 서버의 실측 기록을 사용합니다.", error_code="SAVED_EVIDENCE_ONLY")
            products, golden = read_inputs()
            measured = compare_real(saved_runs(products, golden))
            delta = measured["delta"]
            return ok({**measured, "provenance": "saved_full_golden", "official_ragas": True,
                       "improvement_delta": delta, "tolerance": request.tolerance,
                       "regression_passed": all(v >= -request.tolerance for v in delta.values())
                       if measured["complete"] else None}, live=True)
        if not isinstance(request, RegressionRequest):
            raise SharedException("오프라인 회귀 예제 입력이 필요합니다.", status_code=422,
                                  error_code="OFFLINE_SCORES_REQUIRED")
        return ok(regression(request))

    return app


app = create_app()
