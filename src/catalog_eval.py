"""Run reproducible CH4 catalog evaluation. Does not modify the team database."""
import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

from shared.services.recommend import weighted_rrf

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data/korean_products.json"
GOLD = ROOT / "data/catalog_golden_qa.json"
BLOB = "539b5b58697c9ea7634a0291017bd65243e18599"
TABLE = "ch4_personal_catalog_v1"
MODES = ("vector_only", "hybrid_rerank")
METRICS = ("context_precision", "context_recall", "faithfulness", "answer_relevancy")


def read_inputs():
    raw = CATALOG.read_bytes()
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != BLOB:
        raise ValueError("Official catalog hash mismatch.")
    rows = json.loads(raw)
    products = {row["product_id"]: row for row in rows}
    if len(rows) != 1000 or len(products) != 1000:
        raise ValueError("Expected 1000 unique official products.")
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


def product_text(row):
    return (f"{row['title']} | 모델: {row['model_code']} | 품목: {row['category']} | "
            f"가격: {row['price']}원 | 사양: {row['specs']} | {row['description']}")


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*|[가-힣]+", text.lower())


def embed(client, model, inputs):
    result = client.embeddings.create(model=model, input=inputs, dimensions=1536)
    out = sorted(result.data, key=lambda row: row.index)
    if len(out) != len(inputs) or [row.index for row in out] != list(range(len(inputs))):
        raise RuntimeError("Embedding batch did not return one vector per input.")
    return [json.dumps(row.embedding, allow_nan=False) for row in out]


def initialize(conn):
    if conn.execute("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')").fetchone() != (True,):
        raise RuntimeError("The designated personal DB requires an existing vector extension.")
    conn.execute(f"""CREATE TABLE IF NOT EXISTS {TABLE} (
        id text PRIMARY KEY, fingerprint text NOT NULL, metadata jsonb NOT NULL,
        body text NOT NULL, embedding vector(1536) NOT NULL)""")
    conn.commit()


def sync(conn, client, model, products):
    existing = dict(conn.execute(f"SELECT id, fingerprint FROM {TABLE}").fetchall())
    pending = []
    for key, product in products.items():
        body = product_text(product)
        metadata = json.dumps(product, ensure_ascii=False, sort_keys=True)
        fingerprint = hashlib.sha256(f"{model}:{metadata}".encode()).hexdigest()
        if existing.get(key) != fingerprint:
            pending.append((key, fingerprint, metadata, body))
    sizes = []
    for offset in range(0, len(pending), 100):
        batch = pending[offset:offset + 100]
        vectors = embed(client, model, [row[3] for row in batch])
        with conn.cursor() as cursor:
            cursor.executemany(f"""INSERT INTO {TABLE} VALUES (%s,%s,%s::jsonb,%s,%s::vector)
                ON CONFLICT (id) DO UPDATE SET fingerprint=excluded.fingerprint,
                metadata=excluded.metadata, body=excluded.body, embedding=excluded.embedding""",
                [(*row, vector) for row, vector in zip(batch, vectors, strict=True)])
        conn.commit()
        sizes.append(len(batch))
    return {"indexed": len(pending), "skipped": len(products) - len(pending), "batches": sizes}


def json_completion(client, model, instructions, payload):
    r = client.chat.completions.create(model=model, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": instructions},
                  {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
    return json.loads(r.choices[0].message.content)


def rerank(client, model, question, candidate_ids, bodies, k):
    result = json_completion(client, model,
        '상품 검색 순위 평가자다. 근거를 제공하는 상품 ID를 질문 관련성 순으로 골라 JSON {"ids":[...]}로 출력한다. 후보 외 ID를 만들지 않는다.',
        {"question": question, "candidates": [{"id": key, "text": bodies[key]} for key in candidate_ids]})
    suggested = result.get("ids")
    if not isinstance(suggested, list) or any(not isinstance(key, str) for key in suggested):
        raise ValueError("Reranker did not return a list of product IDs.")
    return list(dict.fromkeys([key for key in suggested if key in candidate_ids] + candidate_ids))[:k]


def answer(client, model, question, ranked, bodies):
    contexts = [bodies[key] for key in ranked]
    result = json_completion(client, model,
        '제공된 상품 문맥에서 확인되는 사실만 한국어로 간결히 답한다. 근거 부족을 명시한다. JSON {"answer":"..."}만 출력한다.',
        {"question": question, "contexts": contexts})
    response = result.get("answer")
    if not isinstance(response, str) or not response.strip():
        raise ValueError("Model returned no answer.")
    return response, contexts


def retrieve(conn, vector, question, ids, texts, bm25, top_k=5):
    dense = [row[0] for row in conn.execute(
        f"SELECT id FROM {TABLE} WHERE id = ANY(%s) ORDER BY embedding <=> %s::vector, id LIMIT 20",
        (ids, vector)).fetchall()]
    qt = tokens(question)
    scores = bm25.get_scores(qt)
    matches = [i for i, doc in enumerate(texts) if set(qt).intersection(doc)]
    lexical = sorted(matches, key=lambda i: (-scores[i], ids[i]))[:20]
    candidates = weighted_rrf([[ids[i] for i in lexical], dense], weights=(0.55, 0.45))
    return dense[:top_k], candidates[:10]


def build_dataset(records, dataset_factory):
    return dataset_factory.from_dict({
        "user_input": [r["question"] for r in records],
        "response": [r["answer"] for r in records],
        "retrieved_contexts": [r["contexts"] for r in records],
        "reference": [r["reference"] for r in records],
    })


def measure(records, chat_model, embedding_model, key):
    from datasets import Dataset
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall
    from ragas.run_config import RunConfig

    class JudgeChatOpenAI(ChatOpenAI):
        def _get_request_payload(self, input_, *, stop=None, **kwargs):
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            if chat_model.startswith("gpt-6"):
                # The legacy RAGAS wrapper injects 0.01/0.3, which this model rejects.
                payload.pop("temperature", None)
            return payload

    evaluation = evaluate(
        build_dataset(records, Dataset),
        metrics=[LLMContextPrecisionWithReference(), LLMContextRecall(), Faithfulness(), AnswerRelevancy()],
        llm=LangchainLLMWrapper(JudgeChatOpenAI(model=chat_model, api_key=key, timeout=45, max_retries=1)),
        embeddings=LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=embedding_model, api_key=key,
                                                               dimensions=1536, max_retries=1)),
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


def run_live(products, cases, *, dsn, key, chat_model, embedding_model):
    from openai import OpenAI
    from psycopg import connect
    from rank_bm25 import BM25Okapi

    client = OpenAI(api_key=key, timeout=45, max_retries=1)
    ids = sorted(products)
    bodies = {key: product_text(products[key]) for key in ids}
    texts = [tokens(bodies[key]) for key in ids]
    bm25 = BM25Okapi(texts)
    records = {mode: [] for mode in MODES}
    with connect(dsn, connect_timeout=5) as conn:
        initialize(conn)
        first = sync(conn, client, embedding_model, products)
        second = sync(conn, client, embedding_model, products)
        for case in cases:
            question = case["question"]
            started = time.monotonic()
            vector = embed(client, embedding_model, [question])[0]
            dense, candidates = retrieve(conn, vector, question, ids, texts, bm25)
            retrieve_seconds = time.monotonic() - started
            for mode in MODES:
                started = time.monotonic()
                ranked = dense if mode == "vector_only" else rerank(client, chat_model, question, candidates, bodies, 5)
                response, contexts = answer(client, chat_model, question, ranked, bodies)
                ranks = {key: i for i, key in enumerate(ranked, 1)}
                records[mode].append({"id": case["id"], "type": case["type"], "question": question,
                    "reference": case["reference"], "answer": response, "contexts": contexts,
                    "retrieved_ids": ranked, "expected_ranks": {t["id"]: ranks.get(t["id"]) for t in case["targets"]},
                    "shared_retrieval_seconds": round(retrieve_seconds, 3),
                    "rerank_and_answer_seconds": round(time.monotonic() - started, 3)})
    for mode in MODES:
        for row, values in zip(records[mode], measure(records[mode], chat_model, embedding_model, key), strict=True):
            row["metrics"] = values
    return {"official_ragas": True, "model": chat_model, "embedding_model": embedding_model,
            "catalog_git_blob": BLOB, "sync_first": first, "sync_second": second,
            "comparison": compare(records), "runs": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Opt in to OpenAI calls and writes to personal PGVector.")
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
    dsn = os.getenv("CH4_DATABASE_URL", "").replace("postgresql+psycopg://", "postgresql://", 1)
    key = os.getenv("OPENAI_API_KEY")
    if not dsn or not key:
        parser.error("Set CH4_DATABASE_URL (personal PGVector) and OPENAI_API_KEY in the local .env.")
    db = urlsplit(dsn)
    if db.scheme not in ("postgres", "postgresql") or db.hostname not in ("localhost", "127.0.0.1", "::1") or db.path != "/ch4_personal":
        parser.error("Use the dedicated local PostgreSQL database ch4_personal, not the team DB.")
    if args.limit is not None and not 1 <= args.limit < len(cases):
        parser.error("--limit must be between 1 and the full dataset size minus 1.")
    result = run_live(products, cases[:args.limit], dsn=dsn, key=key,
                      chat_model=os.getenv("CH4_CHAT_MODEL", "gpt-6-luna"),
                      embedding_model=os.getenv("CH4_EMBEDDING_MODEL", "text-embedding-3-small"))
    result["scope"] = "smoke_only" if args.limit else "full_golden"
    if args.limit and args.output == ROOT / "evidence/catalog_eval_live.json":
        args.output = ROOT / "evidence/catalog_eval_smoke.json"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["comparison"], ensure_ascii=False, indent=2))
    if not result["comparison"]["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
