"""CH4 개인 준비본. 기본·유일 실행은 오프라인이며 실제 키/DB/LLM을 읽거나 호출하지 않는다."""
from contextlib import asynccontextmanager
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI

from shared.core.config import settings
from shared.core.exception_handlers import register_exception_handlers
from shared.core.logger import configure_logging, get_logger
from shared.core.schemas import APIResponse
from shared.core.vector_store import get_vector_store
from shared.models import (AskRequest, CatalogRequest, EvaluationRequest, IndexRequest,
                           KoreanProductMetadata, PolicyDocument, PreviewRequest, RegressionRequest,
                           SearchRequest, UserActivityLog)
from shared.services.chatbot import PolicyIndex, preview
from shared.services.evaluation import collect, regression
from shared.services.recommend import Catalog
from shared.services.samples import prepare_samples

ROOT = Path(__file__).resolve().parents[1]


def create_app(data_dir: Path | None = None):
    data_dir = data_dir or ROOT / "data"

    @asynccontextmanager
    async def lifespan(app):
        configure_logging()
        logger = get_logger("ch4.personal")
        prepare_samples(data_dir)
        app.state.services = SimpleNamespace(
            policies=PolicyIndex(get_vector_store(settings.chatbot_collection)),
            catalog=Catalog(get_vector_store(settings.recommend_collection)))
        app.state.data_dir = data_dir
        logger.info("lifespan ready execution=offline_synthetic samples=3 collections=in_memory PGVector_initialized=false")
        try:
            yield
        finally:
            logger.info("lifespan shutdown execution=offline_synthetic")

    app = FastAPI(title="CH4 개인 주거 RAG — 오프라인 준비본", lifespan=lifespan)
    register_exception_handlers(app)

    def ok(data):
        return APIResponse.ok({"execution": settings.execution, **data})

    def read_sample(name):
        return json.loads((app.state.data_dir / name).read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> APIResponse[dict]:
        return ok({"ready": True, "backend": "in_memory", "external_calls_enabled": False})

    @app.post("/v1/chatbot/chunks/preview")
    def chunks_preview(request: PreviewRequest) -> APIResponse[dict]:
        return ok(preview(request))

    @app.post("/v1/chatbot/documents/index")
    def documents_index(request: IndexRequest) -> APIResponse[dict]:
        docs = request.documents
        if docs is None:
            docs = [PolicyDocument.model_validate(row) for row in read_sample("offline_policies.json")]
        return ok(app.state.services.policies.index(docs))

    @app.post("/v1/chatbot/ask")
    def ask(request: AskRequest) -> APIResponse[dict]:
        return ok(app.state.services.policies.ask(request))

    @app.post("/v1/recommend/catalog/sync")
    def catalog_sync(request: CatalogRequest) -> APIResponse[dict]:
        items = request.items
        if items is None:
            items = [KoreanProductMetadata.model_validate(row) for row in read_sample("offline_catalog.json")]
        return ok(app.state.services.catalog.sync(items))

    @app.post("/v1/recommend/search/hybrid")
    def hybrid(request: SearchRequest) -> APIResponse[dict]:
        items = app.state.services.catalog.search(request.query, category=request.category,
                                                  budget=request.max_budget, k=request.top_k)
        return ok({"items": [item.model_dump() for item in items], "embedding": "offline_hash_128"})

    @app.post("/v1/recommend/personalized")
    def personalized(request: UserActivityLog) -> APIResponse[dict]:
        return ok(app.state.services.catalog.personalized(request))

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
