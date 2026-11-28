"""교안의 추상 반환형을 유지하는 오프라인 팩토리. PGVector/LLM 실연결은 미구현."""
import hashlib
import math
import re
from typing import Any, Protocol

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore, VectorStore

from shared.core.exceptions import SharedException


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


def get_llm() -> BaseChatModel:
    return FakeListChatModel(responses=["오프라인 모델 대역입니다."])


def get_embeddings() -> Embeddings:
    return OfflineEmbeddings()


def get_vector_store(collection_name: str) -> VectorStore:
    return InMemoryVectorStore(embedding=get_embeddings())


class DBConnection(Protocol):
    def cursor(self) -> Any: ...
    def commit(self) -> None: ...
    def rollback(self) -> None: ...
    def close(self) -> None: ...


def get_raw_db_connection() -> DBConnection:
    raise SharedException("실제 DB 연결은 이번 오프라인 준비 범위에 포함되지 않습니다.",
                          status_code=503, error_code="EXTERNAL_EXECUTION_DISABLED")
