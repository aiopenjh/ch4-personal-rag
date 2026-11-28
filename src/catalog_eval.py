"""Run reproducible CH4 catalog evaluation. Does not modify the team database."""
import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

from pydantic import BaseModel

from shared.core.config import LiveSettings
from shared.core.exceptions import SharedException
from shared.core.vector_store import initialize_runtime
from shared.services.recommend import (CATALOG_TABLE as TABLE, catalog_tokens as tokens,
                                       catalog_fingerprint, initialize_catalog as initialize, product_text, ranked_products,
                                       sync_catalog)

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data/korean_products.json"
GOLD = ROOT / "data/catalog_golden_qa.json"
BLOB = "539b5b58697c9ea7634a0291017bd65243e18599"
MODES = ("vector_only", "hybrid_rerank")
METRICS = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


def read_products():
    raw = CATALOG.read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != BLOB:
        raise ValueError("Official catalog hash mismatch.")
    rows = json.loads(raw)
    products = {row["product_id"]: row for row in rows}
    if len(rows) != 1000 or len(products) != 1000:
        raise ValueError("Expected 1000 unique official products.")
    return products


def read_inputs():
    products = read_products()
    cases = json.loads(GOLD.read_text(encoding="utf-8"))
    if len({case["id"] for case in cases}) != len(cases) or {
        case["type"] for case in cases
    } != {"exact_keyword", "single_hop", "multi_hop"}:
        raise ValueError("Expected unique IDs and all three golden question types.")
    for case in cases:
        reference = []
        for target in case["targets"]:
            row = products[target["id"]]
            if row["model_code"] != target["model"] or any(
                str(value) not in str(row[key]) for key, value in target["facts"].items()
            ):
                raise ValueError(f"Golden evidence mismatch: {case['id']}")
            facts = [f"{ {'price': '가격', 'specs': '사양'}[key] }: {value}"
                     for key, value in target["facts"].items()]
            reference.append(f"{target['model']}: " + "; ".join(facts))
        case["reference"] = " / ".join(reference)
    return products, cases


class CandidateOrder(BaseModel):
    ids: list[str]


class CatalogAnswer(BaseModel):
    answer: str


def structured_completion(chat, schema, instructions, payload):
    result = chat.with_structured_output(schema).invoke([
        ("system", instructions), ("human", json.dumps(payload, ensure_ascii=False))])
    return schema.model_validate(result)


def rerank(chat, question, candidate_ids, bodies, k):
    result = structured_completion(chat, CandidateOrder,
        '상품 검색 순위 평가자다. 근거를 제공하는 상품 ID를 질문 관련성 순으로 골라 JSON {"ids":[...]}로 출력한다. 후보 외 ID를 만들지 않는다.',
        {"question": question, "candidates": [{"id": key, "text": bodies[key]} for key in candidate_ids]})
    return list(dict.fromkeys([key for key in result.ids if key in candidate_ids] + candidate_ids))[:k]


def answer(chat, question, ranked, bodies):
    contexts = [bodies[key] for key in ranked]
    result = structured_completion(chat, CatalogAnswer,
        '제공된 상품 문맥에서 확인되는 사실만 한국어로 간결히 답한다. 근거 부족을 명시한다. JSON {"answer":"..."}만 출력한다.',
        {"question": question, "contexts": contexts})
    response = result.answer.strip()
    if not response:
        raise ValueError("Model returned no answer.")
    return response, contexts


def retrieve(conn, vector, question, ids, texts, bm25, top_k=5):
    dense, candidates = ranked_products(conn, vector, question, ids, texts, bm25)
    return dense[:top_k], candidates[:10]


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
    from shared.services.evaluation import diagnose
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


def collect_live(products, cases, runtime, modes=MODES):
    from rank_bm25 import BM25Okapi

    ids = sorted(products)
    bodies = {key: product_text(products[key]) for key in ids}
    texts = [tokens(bodies[key]) for key in ids]
    bm25 = BM25Okapi(texts)
    records = {mode: [] for mode in modes}
    with runtime.connect() as conn:
        saved = dict(conn.execute(f"SELECT id, fingerprint FROM {TABLE}").fetchall())
        if any(saved.get(i) != catalog_fingerprint(runtime.config.embedding_model, products[i])[0] for i in ids):
            raise SharedException("공식 상품 색인과 임베딩 모델을 먼저 동기화하세요.", status_code=409,
                                  error_code="CATALOG_SYNC_REQUIRED")
        for case in cases:
            question = case["question"]
            started = time.monotonic()
            retrieval_error = None
            try:
                vector = json.dumps(runtime.embeddings.embed_query(question), allow_nan=False)
                with conn.transaction():
                    dense, candidates = retrieve(conn, vector, question, ids, texts, bm25)
            except Exception as exc:
                retrieval_error = {"stage": "retrieval", "type": type(exc).__name__}
            retrieve_seconds = time.monotonic() - started
            for mode in modes:
                started = time.monotonic()
                error = retrieval_error
                ranked, contexts, response = [], [], None
                if error is None:
                    try:
                        ranked = dense if mode == "vector_only" else rerank(runtime.chat, question, candidates, bodies, 5)
                    except Exception as exc:
                        error = {"stage": "rerank", "type": type(exc).__name__}
                if error is None:
                    contexts = [bodies[key] for key in ranked]
                    try:
                        response, contexts = answer(runtime.chat, question, ranked, bodies)
                    except Exception as exc:
                        error = {"stage": "answer", "type": type(exc).__name__}
                ranks = {key: i for i, key in enumerate(ranked, 1)}
                records[mode].append({"id": case["id"], "type": case["type"], "question": question,
                    "reference": case["reference"], "answer": response, "contexts": contexts,
                    "retrieved_ids": ranked, "expected_ranks": {t["id"]: ranks.get(t["id"]) for t in case["targets"]},
                    "shared_retrieval_seconds": round(retrieve_seconds, 3),
                    "rerank_and_answer_seconds": round(time.monotonic() - started, 3),
                    "error": error, "metrics": dict.fromkeys(METRICS)})
    return records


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


def run_live(products, cases, runtime):
    model = runtime.config.embedding_model
    def embed_batch(texts):
        return [json.dumps(v, allow_nan=False) for v in runtime.embeddings.embed_documents(texts)]

    with runtime.connect() as conn:
        initialize(conn)
        first = sync_catalog(conn, embed_batch, model, products)
        second = sync_catalog(conn, embed_batch, model, products)
    records = collect_live(products, cases, runtime)
    for mode in MODES:
        score_live(records[mode], runtime)
    return {"official_ragas": True, "model": runtime.config.chat_model, "embedding_model": model,
            "catalog_git_blob": BLOB, "sync_first": first, "sync_second": second,
            "comparison": compare(records), "runs": records}


def saved_runs(products, cases):
    path = Path(os.getenv("CH4_EVAL_RESULT_PATH", str(ROOT / "evidence/catalog_eval_live.json")))
    if not path.is_file():
        raise SharedException("로컬 전체 실측 결과를 준비하세요.", status_code=409,
                              error_code="EVALUATION_EVIDENCE_REQUIRED")
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        expected = {case["id"]: case for case in cases}
        if (saved["scope"] != "full_golden" or saved["official_ragas"] is not True or saved["catalog_git_blob"] != BLOB
                or set(saved["runs"]) != set(MODES)):
            raise ValueError("Evidence identity mismatch")
        for mode in MODES:
            records = saved["runs"][mode]
            if len(records) != len(expected) or {r["id"] for r in records} != expected.keys():
                raise ValueError("Golden IDs mismatch")
            for row in records:
                case = expected[row["id"]]
                ids = row["retrieved_ids"]
                ranks = {key: i for i, key in enumerate(ids, 1)}
                if (any(row[key] != case[key] for key in ("type", "question", "reference")) or len(ranks) != len(ids)
                        or len(ids) > 5 or row["contexts"] != [product_text(products[key]) for key in ids]
                        or row["expected_ranks"] != {target["id"]: ranks.get(target["id"]) for target in case["targets"]}
                        or set(row["metrics"]) != set(METRICS)):
                    raise ValueError("Evidence row mismatch")
                for key, value in row["metrics"].items():
                    lower = -1 if key == "answer_relevancy" else 0
                    if value is not None and (type(value) not in (int, float) or not lower <= value <= 1):
                        raise ValueError("Invalid metric value")
        if compare(saved["runs"]) != saved["comparison"]:
            raise ValueError("Stored comparison mismatch")
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        raise SharedException("저장 실측과 현재 골든 QA 또는 검색 근거가 일치하지 않습니다.", status_code=409,
                              error_code="EVALUATION_EVIDENCE_MISMATCH") from None
    return saved["runs"]


def summarize_mode(records, mode, source, collect_only):
    from shared.services.evaluation import diagnose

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
            "diagnostics": {row["id"]: diagnose(row["metrics"]) for row in records}, "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Opt in to model calls and writes to personal PGVector.")
    parser.add_argument("--limit", type=int, help="Smoke only, not final evidence.")
    parser.add_argument("--output", type=Path, default=ROOT / "evidence/catalog_eval_live.json")
    args = parser.parse_args()
    products, cases = read_inputs()
    if not args.execute:
        print(json.dumps({"catalog_products": len(products), "catalog_git_blob": BLOB,
                          "golden_cases": len(cases), "types": sorted({q["type"] for q in cases}),
                          "modes": MODES, "official_ragas": False}, ensure_ascii=False))
        return
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
    if args.limit is not None and not 1 <= args.limit < len(cases):
        parser.error("--limit must be between 1 and the full dataset size minus 1.")
    if args.limit and args.output == ROOT / "evidence/catalog_eval_live.json":
        args.output = ROOT / "evidence/catalog_eval_smoke.json"
    if args.output.exists():
        parser.error("Output already exists. Use a new --output filename to preserve measurements.")
    try:
        runtime = initialize_runtime(LiveSettings.from_env())
    except Exception as exc:
        parser.error(f"CH4 DB/model startup failed ({type(exc).__name__}).")
    result = run_live(products, cases[:args.limit], runtime)
    result["scope"] = "smoke_only" if args.limit else "full_golden"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(result["comparison"], ensure_ascii=False, indent=2))
    if not result["comparison"]["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
