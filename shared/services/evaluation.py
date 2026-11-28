"""Local RAGAS threshold diagnostics for housing-law evaluation."""


def diagnose(scores):
    rules = {"context_recall": ("RETRIEVAL_FAILURE", "1차 후보 누락·필터와 BM25 가중치를 확인"),
             "context_precision": ("CONTEXT_NOISE", "반환 후보와 재정렬 순위를 확인"),
             "faithfulness": ("UNSUPPORTED_CLAIM", "실제 주입 근거·인용·출력 제약을 확인"),
             "answer_relevancy": ("ANSWER_IRRELEVANCE", "질문 의도와 답변의 대응을 확인")}
    return [{"type": kind, "metric": metric, "prescription": prescription}
            for metric, (kind, prescription) in rules.items()
            if scores.get(metric) is not None and scores[metric] < 0.7]
