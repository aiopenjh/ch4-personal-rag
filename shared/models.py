from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

SearchMode = Literal["vector_only", "hybrid", "hybrid_rerank"]
EvalMode = Literal["vector_only", "hybrid_rerank"]
Question = Annotated[str, Field(min_length=1, max_length=800)]
LeaseType = Literal["전세", "월세"]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PreviewRequest(RequestModel):
    text: str = Field(min_length=1, max_length=30000)
    small_chunk_size: int = Field(default=550, ge=20, le=4000)
    large_chunk_size: int = Field(default=1100, ge=20, le=8000)
    chunk_overlap: int = Field(default=100, ge=0)

    @model_validator(mode="after")
    def sizes(self):
        if self.large_chunk_size < self.small_chunk_size or self.chunk_overlap >= self.small_chunk_size:
            raise ValueError("large 크기는 small 이상, overlap은 small보다 작아야 합니다.")
        return self


class IndexRequest(RequestModel):
    """Only the pinned public corpus can be indexed."""


class SearchScope(RequestModel):
    law_name: str | None = Field(default=None, min_length=1, max_length=90)
    snapshot: date | None = None
    min_similarity: FiniteFloat | None = Field(default=None, ge=0, le=1)


class ChatQuestion(SearchScope):
    question: Question
    confirmed_lease: LeaseType | None = None

    def resolved_question(self) -> str:
        if self.confirmed_lease is None:
            return self.question
        return (f"확인된 질문 대상은 {self.confirmed_lease} 임대차계약입니다. "
                f"원질문의 불분명한 대상만 이 계약으로 해석합니다.\n원질문: {self.question}")


class AskRequest(ChatQuestion):
    mode: EvalMode = "hybrid_rerank"
    hyde: bool = False


class ToolAskRequest(ChatQuestion):
    pass


class SearchRequest(SearchScope):
    query: Question
    mode: SearchMode = "hybrid"
    top_k: int = Field(default=5, ge=1, le=10)


class UserActivityLog(RequestModel):
    question: Question
    recent_questions: list[Question] = Field(default_factory=list, max_length=5)


class CitedAnswerOutput(RequestModel):
    answer: str = Field(min_length=1)
    cited_numbers: list[Annotated[int, Field(ge=1)]]


class RewrittenQueryOutput(RequestModel):
    keyword_query: str = Field(min_length=1, max_length=1200)
    semantic_query: str = Field(min_length=1, max_length=1200)


class RerankOutput(RequestModel):
    candidate_indices: list[int]


class ActivityMatch(RequestModel):
    candidate_number: int = Field(ge=1)
    question_number: int = Field(ge=0)
    reason: str = Field(min_length=1, max_length=200)
    evidence_line: str = Field(min_length=8, max_length=240)


class ActivityRanking(RequestModel):
    matches: list[ActivityMatch] = Field(max_length=5)


class AnswerRequirement(RequestModel):
    requirement: Annotated[str, Field(min_length=1, max_length=200)]
    search_query: Annotated[str, Field(min_length=1, max_length=300)]


class AnswerPlan(RequestModel):
    requirements: list[AnswerRequirement] = Field(min_length=1, max_length=4)


class LawQuestionRoute(RequestModel):
    route: Literal["proceed", "needs_clarification", "out_of_scope"]


class RequirementEvidence(RequestModel):
    requirement_number: Annotated[int, Field(ge=1)]
    candidate_numbers: list[Annotated[int, Field(ge=1)]] = Field(max_length=2)


class EvidenceRanking(RequestModel):
    matches: list[RequirementEvidence] = Field(max_length=4)


class AnswerPart(RequestModel):
    requirement_number: Annotated[int, Field(ge=1)]
    text: Annotated[str, Field(min_length=1, max_length=650)]
    cited_numbers: list[Annotated[int, Field(ge=1)]] = Field(min_length=1, max_length=5)


class GroundedAnswer(RequestModel):
    parts: list[AnswerPart] = Field(max_length=4)


class EvaluationRequest(RequestModel):
    mode: EvalMode = "vector_only"
    collect_only: bool = True
    source: Literal["saved", "fresh"] = "saved"
    question_ids: list[str] | None = Field(default=None, min_length=1, max_length=9)


class SavedRegressionRequest(RequestModel):
    tolerance: float = Field(default=0, ge=0, le=0.1)
