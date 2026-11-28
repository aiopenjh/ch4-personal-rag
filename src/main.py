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
                           SearchRequest, UserActivityLog)
from shared.services.chatbot import PgPolicyIndex, PolicyIndex, preview
from shared.services.evaluation import collect, regression
from shared.services.recommend import Catalog, PgCatalog
from shared.services.samples import prepare_samples
from src.catalog_eval import read_products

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
            policies=PgPolicyIndex(runtime) if runtime else PolicyIndex(get_vector_store(settings.chatbot_collection)),
            catalog=PgCatalog(runtime, read_products()) if runtime else Catalog(get_vector_store(settings.recommend_collection)))
        app.state.data_dir = data_dir
        app.state.runtime = runtime
        logger.info("lifespan ready execution=%s backend=%s embeddings_ready=%s chat_ready=%s", execution,
                    "pgvector" if runtime else "in_memory", bool(runtime), bool(runtime))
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
            return APIResponse.ok({"execution": "live", "ready": True, "backend": "pgvector",
                                   "external_calls_enabled": True, "embedding_dimensions": app.state.runtime.dimensions})
        return ok({"ready": True, "backend": "in_memory", "external_calls_enabled": False})

    @app.post("/v1/chatbot/chunks/preview")
    def chunks_preview(request: PreviewRequest) -> APIResponse[dict]:
        return ok(preview(request))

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
        return ok({"dataset": read_sample("offline_golden_qa.json"), "provenance": "synthetic_local_fixture",
                   "official_catalog_verified": False})

    @app.post("/v1/evaluations/run")
    def evaluate(request: EvaluationRequest) -> APIResponse[dict]:
        return ok(collect(app.state.services.catalog, read_sample("offline_golden_qa.json"),
                          request.mode, request.collect_only))

    @app.post("/v1/evaluations/regression")
    def compare(request: RegressionRequest) -> APIResponse[dict]:
        return ok(regression(request))

    return app


app = create_app()
