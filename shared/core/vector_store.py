"""Provider-neutral chat, embeddings and CH4 database factories."""
from dataclasses import dataclass
import hashlib
from importlib import import_module
import json
import math
import re
from typing import Any, Protocol

from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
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


def _load_model(path, model, contract):
    module, separator, name = path.partition(":")
    if not separator or not module or not name:
        raise ValueError("모델 클래스는 package.module:Class 형식이어야 합니다.")
    instance = getattr(import_module(module), name)(model=model)
    if not isinstance(instance, contract):
        raise TypeError("모델이 필요한 LangChain 인터페이스를 구현하지 않습니다.")
    return instance


def get_llm(config: LiveSettings | None = None) -> BaseChatModel:
    if config is None:
        return FakeListChatModel(responses=["오프라인 모델 대역입니다."])
    return _load_model(config.chat_class, config.chat_model, BaseChatModel)


def get_embeddings(config: LiveSettings | None = None) -> Embeddings:
    if config is None:
        return OfflineEmbeddings()
    return _load_model(config.embedding_class, config.embedding_model, Embeddings)


def get_vector_store(collection_name: str, runtime=None) -> VectorStore:
    if runtime is not None:
        if collection_name != "ch4_personal_policy_v1":
            raise ValueError("지원하지 않는 CH4 문서 컬렉션입니다.")
        return PgPolicyVectorStore(runtime)
    return InMemoryVectorStore(embedding=get_embeddings())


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


class PgPolicyVectorStore(VectorStore):
    def __init__(self, runtime):
        self.runtime = runtime
        self.model_key = f"{runtime.config.embedding_class}:{runtime.config.embedding_model}"
        with runtime.connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS ch4_personal_policy_v1 (
                id text PRIMARY KEY, doc_id text NOT NULL, department text NOT NULL,
                content_hash text NOT NULL, model_key text NOT NULL, body text NOT NULL,
                metadata jsonb NOT NULL, embedding vector(1536) NOT NULL)""")

    @property
    def embeddings(self) -> Embeddings:
        return self.runtime.embeddings

    @classmethod
    def from_texts(cls, texts, embedding, metadatas=None, *, runtime, **kwargs):
        if embedding is not runtime.embeddings:
            raise ValueError("실행 설정의 임베딩을 사용하세요.")
        store = cls(runtime)
        store.add_texts(texts, metadatas, **kwargs)
        return store

    def add_texts(self, texts, metadatas=None, **kwargs):
        if metadatas is None:
            raise ValueError("CH4 문서 적재에는 청크 메타데이터가 필요합니다.")
        docs = [Document(id=meta["chunk_id"], page_content=text, metadata=meta)
                for text, meta in zip(texts, metadatas, strict=True)]
        with self.runtime.connect() as conn:
            self._upsert(conn, docs)
        return [doc.id for doc in docs]

    def _upsert(self, conn, docs):
        if not docs:
            return
        vectors = self.embeddings.embed_documents([doc.page_content for doc in docs])
        with conn.cursor() as cursor:
            cursor.executemany("""INSERT INTO ch4_personal_policy_v1
                (id, doc_id, department, content_hash, model_key, body, metadata, embedding)
                VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s::vector)
                ON CONFLICT (id) DO UPDATE SET doc_id=excluded.doc_id, department=excluded.department,
                content_hash=excluded.content_hash, model_key=excluded.model_key, body=excluded.body,
                metadata=excluded.metadata, embedding=excluded.embedding""",
                [(doc.id, doc.metadata["doc_id"], doc.metadata["department"], doc.metadata["content_hash"],
                  self.model_key, doc.page_content, json.dumps(doc.metadata, ensure_ascii=False),
                  json.dumps(vector, allow_nan=False)) for doc, vector in zip(docs, vectors, strict=True)])

    def _fetch_existing_hashes(self, conn, doc_ids):
        return {cid: (digest, model) for cid, digest, model in conn.execute(
            "SELECT id, content_hash, model_key FROM ch4_personal_policy_v1 WHERE doc_id = ANY(%s)",
            (doc_ids,))}

    def replace_document_chunks(self, doc_ids, chunks):
        with self.runtime.connect() as conn:
            for doc_id in sorted(doc_ids):
                conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("ch4_policy:" + doc_id,))
            existing = self._fetch_existing_hashes(conn, doc_ids)
            changed = [doc for cid, doc in chunks.items()
                       if existing.get(cid) != (doc.metadata["content_hash"], self.model_key)]
            removed = sorted(existing.keys() - chunks.keys())
            self._upsert(conn, changed)
            if removed:
                conn.execute("DELETE FROM ch4_personal_policy_v1 WHERE id = ANY(%s)", (removed,))
        return {"indexed_chunks": len(changed), "skipped_chunks": len(chunks) - len(changed),
                "deleted_chunks": len(removed)}

    def similarity_search_with_score(self, query, k=4, **kwargs):
        department = (kwargs.get("filter") or {}).get("department")
        vector = json.dumps(self.embeddings.embed_query(query), allow_nan=False)
        with self.runtime.connect() as conn:
            rows = conn.execute("""SELECT body, metadata, 1 - (embedding <=> %s::vector) AS similarity
                FROM ch4_personal_policy_v1 WHERE model_key = %s AND (%s::text IS NULL OR department = %s)
                ORDER BY similarity DESC, id LIMIT %s""",
                (vector, self.model_key, department, department, k)).fetchall()
        return [(Document(page_content=body, metadata=meta), score) for body, meta, score in rows]

    def similarity_search(self, query, k=4, **kwargs):
        return [doc for doc, _ in self.similarity_search_with_score(query, k, **kwargs)]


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
