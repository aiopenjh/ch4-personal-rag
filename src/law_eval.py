"""Evaluate the same housing-law golden questions on two personal CH4 search modes."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import time

from shared.core.config import LiveSettings
from shared.core.exceptions import SharedException
from shared.core.vector_store import initialize_runtime
from shared.services.evaluation import diagnose
from shared.services.law import DATA, LawCorpus, LawIndex

ROOT = Path(__file__).resolve().parents[1]
GOLD = DATA / "law_golden_qa.json"
RESULT = ROOT / "evidence/law_eval_requirements_v1.json"
MODES = ("vector_only", "hybrid_rerank")
METRICS = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


def read_inputs(corpus):
    raw = GOLD.read_bytes()
    cases = json.loads(raw)
    case_types = ("exact_keyword", "single_hop", "multi_hop")
    if (len(cases) != 9 or len({case["id"] for case in cases}) != 9
            or any(sum(c["type"] == kind for c in cases) != 3 for kind in case_types)):
        raise ValueError("법령 골든 QA는 세 유형별 3개씩이어야 합니다.")
    for case in cases:
        if not case["evidence"] or not case["reference"].strip() or not case["question"].strip():
            raise ValueError(f"골든 근거가 비었습니다: {case['id']}")
        for item in case["evidence"]:
            article = corpus.articles[item["row_id"]]
            if not item["quote"].strip() or item["quote"] not in article["text"] or not any(
                d.metadata["row_id"] == item["row_id"] and item["quote"] in d.page_content
                for d in corpus.documents.values()
            ):
                raise ValueError(f"골든 원문·청크 근거 불일치: {case['id']}")
    return cases, sha256(raw).hexdigest()


def support(case, docs):
    return [any(item["row_id"] == d.metadata["row_id"] and item["quote"] in d.page_content for d in docs)
            for item in case["evidence"]]


def collect_live(index, cases, modes=MODES):
    index.require_index()
    records = {mode: [] for mode in modes}
    for case in cases:
        question = case["question"]
        start = time.perf_counter()
        retrieval_error = None
        try:
            dense = index._dense(question)
        except Exception as exc:
            dense = []
            retrieval_error = {"stage": "vector_search", "type": type(exc).__name__,
                               "code": getattr(exc, "error_code", None)}
        dense_seconds = time.perf_counter() - start
        for mode in modes:
            start = time.perf_counter()
            error = retrieval_error
            docs, answer, trace = [], None, {}
            if error is None:
                try:
                    docs, trace = index.retrieve_for_answer(question, mode, dense=dense)
                except Exception as exc:
                    error = {"stage": "search_or_rerank", "type": type(exc).__name__,
                             "code": getattr(exc, "error_code", None)}
            if error is None:
                try:
                    answer = index.answer(question, docs, requirements=trace.get("requirements"))
                except Exception as exc:
                    error = {"stage": "answer", "type": type(exc).__name__,
                             "code": getattr(exc, "error_code", None)}
            records[mode].append({"id": case["id"], "type": case["type"], "question": question,
                "reference": case["reference"], "answer": answer["answer"] if answer else None,
                "status": answer["status"] if answer else None,
                "contexts": [doc.page_content for doc in docs],
                "retrieved_ids": [doc.id for doc in docs],
                "source_chunk_ids": [item["chunk_id"] for item in answer["sources"]] if answer else [],
                "missing_requirements": answer.get("missing_requirements", []) if answer else [],
                "retrieval_trace": trace,
                "evidence_found": support(case, docs), "shared_vector_seconds": round(dense_seconds, 3),
                "search_and_answer_seconds": round(time.perf_counter() - start, 3),
                "error": error, "metrics": dict.fromkeys(METRICS)})
    return records


def build_dataset(records, dataset_factory):
    return dataset_factory.from_dict({
        "user_input": [r["question"] for r in records],
        "response": [r["answer"] for r in records],
        "retrieved_contexts": [r["contexts"] for r in records],
        "reference": [r["reference"] for r in records],
    })


def measure(records, runtime):
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
    from datasets import Dataset
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall
    from ragas.run_config import RunConfig

    evaluation = evaluate(
        build_dataset(records, Dataset),
        metrics=[LLMContextPrecisionWithReference(), LLMContextRecall(), Faithfulness(), AnswerRelevancy()],
        llm=LangchainLLMWrapper(runtime.chat, bypass_temperature=True, bypass_n=True),
        embeddings=LangchainEmbeddingsWrapper(runtime.embeddings),
        run_config=RunConfig(timeout=90, max_retries=1, max_workers=2),
        raise_exceptions=False, show_progress=False,
    )
    return [metric_values(row) for row in evaluation.scores]


def metric_values(row):
    names = {"context_precision": "llm_context_precision_with_reference",
             "context_recall": "context_recall", "faithfulness": "faithfulness",
             "answer_relevancy": "answer_relevancy"}
    values = {key: row.get(label) for key, label in names.items()}
    return {key: float(value) if isinstance(value, (float, int)) and math.isfinite(value) else None
            for key, value in values.items()}


def compare(by_mode):
    base, improved = [{r["id"]: r for r in by_mode[mode]} for mode in MODES]
    ids = sorted(base)
    if not ids or set(ids) != set(improved) or len(ids) != len(by_mode[MODES[0]]) or len(ids) != len(by_mode[MODES[1]]):
        raise ValueError("Both modes must use exactly the same unique golden IDs.")
    # Headline deltas only when every item has all four paired measurements.
    valid = [i for i in ids if all(group[i]["metrics"].get(m) is not None
                                    for m in METRICS for group in (base, improved))]
    summary = {mode: {m: sum(group[i]["metrics"][m] for i in valid) / len(valid) if valid else None
                      for m in METRICS} for mode, group in zip(MODES, (base, improved))}
    delta = ({m: round(summary[MODES[1]][m] - summary[MODES[0]][m], 8) for m in METRICS}
             if len(valid) == len(ids) else dict.fromkeys(METRICS))
    return {"complete": len(valid) == len(ids), "paired_cases": len(valid), "total_cases": len(ids),
            "missing_ids": sorted(set(ids) - set(valid)), "paired_mean": summary, "delta": delta,
            "regression_passed": all(v >= 0 for v in delta.values()) if len(valid) == len(ids) else None,
            "diagnostics": {mode: {i: diagnose(group[i]["metrics"]) for i in valid}
                            for mode, group in zip(MODES, (base, improved))}}


def score_live(records, runtime):
    valid = [row for row in records if not row["error"]]
    if valid:
        try:
            scores = measure(valid, runtime)
            if len(scores) != len(valid):
                raise ValueError("RAGAS score count mismatch")
        except Exception as exc:
            for row in valid:
                row["error"] = {"stage": "judge", "type": type(exc).__name__}
            return
        for row, values in zip(valid, scores, strict=True):
            row["metrics"] = values
            missing = [key for key, value in values.items() if value is None]
            if missing:
                row["error"] = {"stage": "judge", "missing_metrics": missing}


def summarize_mode(records, mode, source, collect_only):

    if collect_only:
        records = [dict(row, metrics=dict.fromkeys(METRICS)) for row in records]
    metrics = {}
    count = {}
    for key in METRICS:
        scores = [r["metrics"][key] for r in records if r["metrics"][key] is not None]
        count[key] = len(scores)
        metrics[key] = sum(scores) / len(scores) if scores else None
    complete = all(n == len(records) for n in count.values())
    return {"mode": mode, "source": source, "official_ragas": not collect_only,
            "evaluation_status": "collected" if collect_only else "measured" if complete else "incomplete",
            "cases": len(records), "metrics": metrics, "measured_counts": count,
            "retrieval": {"hit_at_5": sum(any(row["evidence_found"]) for row in records),
                          "full_evidence_at_5": sum(all(row["evidence_found"]) for row in records)},
            "answer_statuses": {status: sum(row["status"] == status for row in records)
                                for status in ("answered", "partial_evidence", "insufficient_evidence", "offline_preview")},
            "diagnostics": {row["id"]: diagnose(row["metrics"]) for row in records}, "records": records}


def run_live(index, cases, golden_hash):
    records = collect_live(index, cases)
    for mode in MODES:
        score_live(records[mode], index.runtime)
    return {"official_ragas": True, "backend": "langchain_pgvector", "domain": "housing_law",
            "answer_pipeline": "requirements_and_linked_law",
            "model": index.runtime.config.chat_model, "embedding_model": index.runtime.config.embedding_model,
            "corpus_sha256": index.corpus.manifest["sha256"], "golden_sha256": golden_hash,
            "profile_sha256": index.corpus.profile_sha256, "collection": index.collection,
            "comparison": compare(records), "runs": records}


def saved_runs(index, cases, golden_hash):
    path = Path(os.getenv("CH4_EVAL_RESULT_PATH", str(RESULT)))
    if not path.is_file():
        raise SharedException("로컬 전체 법령 실측 결과를 준비하세요.", status_code=409,
                              error_code="EVALUATION_EVIDENCE_REQUIRED")
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (saved["scope"] != "full_golden" or saved["official_ragas"] is not True
                or saved["backend"] != "langchain_pgvector" or saved["domain"] != "housing_law"
                or saved["corpus_sha256"] != index.corpus.manifest["sha256"]
                or saved["profile_sha256"] != index.corpus.profile_sha256 or saved["golden_sha256"] != golden_hash
                or saved["embedding_model"] != index.runtime.config.embedding_model
                or saved["model"] != index.runtime.config.chat_model or saved["collection"] != index.collection
                or set(saved["runs"]) != set(MODES)):
            raise ValueError("법령 실측 결과의 입력 지문이 다릅니다.")
        expected = {case["id"]: case for case in cases}
        for mode in MODES:
            records = saved["runs"][mode]
            if len(records) != len(expected) or {r["id"] for r in records} != expected.keys():
                raise ValueError("법령 골든 문항이 다릅니다.")
            for row in records:
                case = expected[row["id"]]
                docs = [index.docs[key] for key in row["retrieved_ids"]]
                if (any(row[key] != case[key] for key in ("type", "question", "reference"))
                        or len(docs) > 5 or len(docs) != len(set(row["retrieved_ids"]))
                        or row["contexts"] != [doc.page_content for doc in docs]
                        or row["evidence_found"] != support(case, docs)
                        or set(row["source_chunk_ids"]) - set(row["retrieved_ids"])
                        or (row["status"] == "insufficient_evidence" and row["source_chunk_ids"])
                        or (row["status"] == "partial_evidence"
                            and (not row["source_chunk_ids"] or not row.get("missing_requirements")))
                        or set(row["metrics"]) != set(METRICS)):
                    raise ValueError("법령 실측 근거가 다릅니다.")
                for key, value in row["metrics"].items():
                    lower = -1 if key == "answer_relevancy" else 0
                    if value is not None and (type(value) not in (int, float) or not lower <= value <= 1):
                        raise ValueError("유효하지 않은 RAGAS 지표")
        if compare(saved["runs"]) != saved["comparison"]:
            raise ValueError("저장된 회귀 차이가 다릅니다.")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        raise SharedException("저장 실측과 현재 법령·골든 QA·모델이 일치하지 않습니다.", status_code=409,
                              error_code="EVALUATION_EVIDENCE_MISMATCH") from None
    return saved["runs"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="CH4 개인 DB 및 모델로 전체 법령 평가를 실행합니다.")
    parser.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    corpus = LawCorpus.load()
    cases, golden_hash = read_inputs(corpus)
    if not args.execute:
        print(json.dumps({"laws": len(corpus.manifest["sources"]), "source_articles": len(corpus.articles),
                          "chunks": len(corpus.documents), "golden_cases": len(cases)},
                         ensure_ascii=False))
        return
    if args.output.exists():
        parser.error("기존 결과를 보존하기 위해 새 --output 경로를 지정하세요.")
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    runtime = initialize_runtime(LiveSettings.from_env())
    index = LawIndex(corpus, runtime)
    result = run_live(index, cases, golden_hash)
    result["scope"] = "full_golden"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result["comparison"], ensure_ascii=False, indent=2))
    if not result["comparison"]["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
