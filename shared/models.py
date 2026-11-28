from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PolicyDocument(RequestModel):
    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    department: str = Field(min_length=1)
    source_url: str | None = None


class PolicyMetadata(RequestModel):
    doc_id: str
    title: str
    department: str
    chunk_index: int
    chunk_id: str
    content_hash: str
    source_url: str | None = None
    fictional: bool = True


class PreviewRequest(RequestModel):
    text: str = Field(min_length=1)
    small_chunk_size: int = Field(default=80, ge=20, le=4000)
    large_chunk_size: int = Field(default=160, ge=20, le=8000)
    chunk_overlap: int = Field(default=10, ge=0)

    @model_validator(mode="after")
    def sizes(self):
        if self.large_chunk_size < self.small_chunk_size or self.chunk_overlap >= self.small_chunk_size:
            raise ValueError("large 크기는 small 이상, overlap은 small보다 작아야 합니다.")
        return self


class IndexRequest(RequestModel):
    documents: list[PolicyDocument] | None = None


class AskRequest(RequestModel):
    question: str = Field(min_length=1)
    department: str = Field(min_length=1)
    score_threshold: float = Field(default=0.1, ge=0, le=1)
    top_k: int = Field(default=5, ge=1, le=10)


class CitedAnswerOutput(RequestModel):
    answer: str = Field(min_length=1)
    cited_numbers: list[Annotated[int, Field(ge=1)]]


class KoreanProductMetadata(RequestModel):
    product_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    model_code: str = Field(min_length=1)
    category: str = Field(min_length=1)
    price: Annotated[FiniteFloat, Field(ge=0)]
    description: str = Field(min_length=1)
    spec: str = Field(min_length=1)
    fictional: bool = True


class CatalogRequest(RequestModel):
    items: list[KoreanProductMetadata] | None = None


class SearchRequest(RequestModel):
    query: str = Field(min_length=1)
    category: str | None = None
    max_budget: Annotated[FiniteFloat, Field(ge=0)] | None = None
    top_k: int = Field(default=5, ge=1, le=20)


class UserActivityLog(RequestModel):
    question: str = Field(min_length=1)
    recent_searches: list[str] = Field(default_factory=list)
    clicked_product_ids: list[str] = Field(default_factory=list)
    budget: Annotated[FiniteFloat, Field(ge=0)] | None = None
    category: str | None = None


class RewrittenQueryOutput(RequestModel):
    keyword_query: str
    semantic_query: str


class RerankOutput(RequestModel):
    candidate_indices: list[int]


class EvaluationRequest(RequestModel):
    mode: Literal["vector_only", "hybrid_rerank"] = "vector_only"
    collect_only: bool = True
    source: Literal["saved", "fresh"] = "saved"
    question_ids: list[str] | None = Field(default=None, min_length=1, max_length=9)


Score = Annotated[FiniteFloat, Field(ge=0, le=1)]


class MetricScores(RequestModel):
    context_precision: Score
    context_recall: Score
    faithfulness: Score
    answer_relevancy: Score


class RegressionRequest(RequestModel):
    baseline: MetricScores
    improved: MetricScores
    provenance: Literal["synthetic_local_test"]
    tolerance: Annotated[FiniteFloat, Field(ge=0, le=0.1)] = 0


class SavedRegressionRequest(RequestModel):
    tolerance: Annotated[FiniteFloat, Field(ge=0, le=0.1)] = 0
