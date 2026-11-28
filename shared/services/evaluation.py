"""오프라인 수집/진단만 실행한다. 실제 RAGAS 지표를 생성하거나 대체하지 않는다."""
from shared.core.exceptions import SharedException

METRICS = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


def diagnose(scores):
    rules = {"context_recall": ("RETRIEVAL_FAILURE", "1차 후보 누락·필터와 BM25 가중치를 확인"),
             "context_precision": ("CONTEXT_NOISE", "반환 후보와 재정렬 순위를 확인"),
             "faithfulness": ("UNSUPPORTED_CLAIM", "실제 주입 근거·인용·출력 제약을 확인"),
             "answer_relevancy": ("ANSWER_IRRELEVANCE", "질문 의도와 답변의 대응을 확인")}
    return [{"type": kind, "metric": metric, "prescription": prescription}
            for metric, (kind, prescription) in rules.items()
            if scores.get(metric) is not None and scores[metric] < 0.7]


def regression(request):
    before = request.baseline.model_dump()
    after = request.improved.model_dump()
    delta = {key: round(after[key] - before[key], 8) for key in METRICS}
    return {"provenance": request.provenance, "official_ragas": False,
            "improvement_delta": delta, "has_improvement": any(v > 0 for v in delta.values()),
            "regression_passed": all(v >= -request.tolerance for v in delta.values()),
            "criterion": "모든 지표의 감소가 tolerance 이내일 때 회귀 통과. 상승 여부는 별도.",
            "diagnostics": diagnose(after)}


def collect(catalog, dataset, mode, collect_only):
    if not collect_only:
        raise SharedException("실제 RAGAS/LLM 평가기는 아직 연결하지 않았으며 외부 호출은 차단됩니다.",
                              status_code=503, error_code="RAGAS_NOT_CONFIGURED")
    records = []
    for qa in dataset:
        hits = catalog.search(qa["question"], vector_only=mode == "vector_only")
        records.append({"id": qa["id"], "question": qa["question"], "type": qa["type"],
                        "contexts": [catalog.text(item) for item in hits],
                        "status": "answered" if hits else "insufficient_evidence",
                        "answer": "[오프라인 가상 발췌] " + " / ".join(item.description for item in hits)
                                  if hits else "제공된 자료에서 확인할 수 없습니다.",
                        "reference": qa["reference"], "retrieved_ids": [i.product_id for i in hits]})
    return {"mode": mode, "records": records, "metrics": dict.fromkeys(METRICS),
            "evaluation_status": "not_measured", "official_ragas": False,
            "required_adapters": ["LangchainLLMWrapper", "LangchainEmbeddingsWrapper", "Dataset", "ragas.evaluate"]}
