"""Provider-neutral chat, embeddings and CH4 database factories."""
from dataclasses import dataclass
import hashlib
from importlib import import_module
import math
import re
from typing import Any, Protocol

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore

from shared.core.exceptions import SharedException
from shared.core.config import LiveSettings, personal_database_url


def tokenize(text: str) -> list[str]:
    """전체 복합 코드·구성 토큰을 함께 유지. 한글 n-gram은 오프라인 실험용이다."""
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)+|[가-힣]+|[a-z0-9]+", text.lower())
    result = list(words)
    for word in words:
        if "-" in word:
            result.extend(word.split("-"))
        if re.fullmatch(r"[가-힣]+", word):
            result.extend(word[i:i + n] for n in (2, 3) for i in range(len(word) - n + 1))
    return result


class OfflineEmbeddings(Embeddings):
    """결정적 해시 벡터128차원. 의미 임베딩 모델/PGVector 성능이라고 주장하지 않는다."""
    def _embed(self, text):
        vector = [0.0] * 128
        for token in tokenize(text):
            vector[int(hashlib.sha256(token.encode()).hexdigest(), 16) % 128] += 1
        norm = math.sqrt(sum(v * v for v in vector)) or 1
        return [v / norm for v in vector]

    def embed_query(self, text):
        return self._embed(text)

    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]


def _load_model(path, model, contract, **options):
    module, separator, name = path.partition(":")
    if not separator or not module or not name:
        raise ValueError("모델 클래스는 package.module:Class 형식이어야 합니다.")
    instance = getattr(import_module(module), name)(model=model, **options)
    if not isinstance(instance, contract):
        raise TypeError("모델이 필요한 LangChain 인터페이스를 구현하지 않습니다.")
    return instance


def get_llm(config: LiveSettings | None = None) -> BaseChatModel:
    if config is None:
        return FakeListChatModel(responses=["오프라인 모델 대역입니다."])
    options = {"reasoning_effort": config.reasoning_effort} if config.reasoning_effort else {}
    return _load_model(config.chat_class, config.chat_model, BaseChatModel, **options)


def get_embeddings(config: LiveSettings | None = None) -> Embeddings:
    if config is None:
        return OfflineEmbeddings()
    return _load_model(config.embedding_class, config.embedding_model, Embeddings)


def get_vector_store(collection_name: str, runtime=None) -> VectorStore:
    if runtime is None:
        return InMemoryVectorStore(embedding=get_embeddings())
    from langchain_postgres import PGVector
    from langchain_postgres.vectorstores import DistanceStrategy

    from sqlalchemy.engine import make_url

    database_url = make_url(personal_database_url(runtime.config.database_url)).set(drivername="postgresql+psycopg")
    return PGVector(embeddings=runtime.embeddings, connection=database_url.render_as_string(hide_password=False),
                    collection_name=collection_name,
                    embedding_length=runtime.dimensions, distance_strategy=DistanceStrategy.COSINE,
                    use_jsonb=True, create_extension=False)


class DBConnection(Protocol):
    def cursor(self) -> Any: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...


def get_raw_db_connection(config: LiveSettings | None = None) -> DBConnection:
    if config is None:
        raise SharedException("오프라인 모드에서 DB를 이용할 수 없습니다.",
                              status_code=503, error_code="EXTERNAL_EXECUTION_DISABLED")
    from psycopg import connect

    return connect(personal_database_url(config.database_url), connect_timeout=5)


@dataclass(frozen=True)
class LiveRuntime:
    config: LiveSettings
    chat: BaseChatModel
    embeddings: Embeddings
    dimensions: int

    def connect(self):
        return get_raw_db_connection(self.config)


def initialize_runtime(config: LiveSettings) -> LiveRuntime:
    with get_raw_db_connection(config) as conn:
        if conn.execute("SELECT current_database(), EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')").fetchone() != ("ch4_personal", True):
            raise ValueError("CH4 전용 DB의 vector 확장이 필요합니다.")
    chat = get_llm(config)
    embeddings = get_embeddings(config)
    vector = embeddings.embed_query("CH4 학습용 임베딩 연결 확인")
    if len(vector) != 1536 or not all(math.isfinite(value) for value in vector):
        raise ValueError("상품 색인과 호환되는 유한한 1536차원 벡터가 필요합니다.")
    if not chat.invoke("CH4 학습용 연결 확인입니다. OK만 출력하세요.").content:
        raise ValueError("채팅 모델 연결 확인에 실패했습니다.")
    return LiveRuntime(config, chat, embeddings, len(vector))
