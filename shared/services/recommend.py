import hashlib
import json
import re

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from shared.core.exceptions import SharedException
from shared.core.vector_store import get_vector_store, tokenize
from shared.models import KoreanProductMetadata, RewrittenQueryOutput, RerankOutput

CATALOG_COLLECTION = "korean_products"


def weighted_rrf(lists, weights=(0.5, 0.5), c=60):
    scores = {}
    for ids, weight in zip(lists, weights):
        for rank, key in enumerate(dict.fromkeys(ids), 1):
            scores[key] = scores.get(key, 0) + weight / (c + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def product_text(row):
    return (f"{row['title']} | 모델: {row['model_code']} | 품목: {row['category']} | "
            f"가격: {row['price']}원 | 사양: {row['specs']} | {row['description']}")


def product_metadata(row):
    return KoreanProductMetadata(product_id=row["product_id"], name=row["title"], model_code=row["model_code"],
                                 category=row["category"], price=row["price"],
                                 description=row["description"], spec=row["specs"])


def catalog_tokens(text):
    words = re.findall(r"[a-z0-9]+(?:[-/][a-z0-9]+)*|[가-힣]+", text.lower())
    return [part for word in words for part in dict.fromkeys([word, *re.split(r"[-/]", word)])]


def catalog_fingerprint(model, product):
    metadata = json.dumps(product, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(f"{model}:{metadata}".encode()).hexdigest()


def catalog_store(runtime):
    return get_vector_store(CATALOG_COLLECTION, runtime)


def catalog_vector_id(product_id):
    return f"{CATALOG_COLLECTION}:{product_id}"


def catalog_fingerprints(store, ids):
    documents = store.get_by_ids([catalog_vector_id(key) for key in ids])
    return {doc.metadata["product_id"]: doc.metadata.get("fingerprint") for doc in documents}


def sync_catalog(store, model, products):
    existing = catalog_fingerprints(store, products)
    pending = []
    for key, product in products.items():
        fingerprint = catalog_fingerprint(model, product)
        if existing.get(key) != fingerprint:
            pending.append(Document(id=catalog_vector_id(key), page_content=product_text(product),
                                    metadata={**product_metadata(product).model_dump(), "fingerprint": fingerprint}))
    sizes = []
    for offset in range(0, len(pending), 100):
        batch = pending[offset:offset + 100]
        store.add_documents(batch, ids=[doc.id for doc in batch])
        sizes.append(len(batch))
    return {"indexed": len(pending), "skipped": len(products) - len(pending), "batches": sizes}


def ranked_products(store, vector, question, ids, texts, bm25, filters=None):
    dense = [doc.metadata["product_id"] for doc, _ in store.similarity_search_with_score_by_vector(
        vector, k=20, filter={"product_id": {"$in": ids}, **(filters or {})})]
    query_tokens = catalog_tokens(question)
    wanted = set(query_tokens)
    scores = bm25.get_scores(query_tokens)
    matches = (i for i, doc in enumerate(texts) if wanted.intersection(doc))
    lexical = sorted(matches, key=lambda i: (-scores[i], ids[i]))[:20]
    return dense, weighted_rrf([[ids[i] for i in lexical], dense], weights=(0.55, 0.45))


class PgCatalog:
    def __init__(self, runtime, products):
        self.runtime = runtime
        self.products = products
        self.model = runtime.config.embedding_model
        self.store = catalog_store(runtime)

    def sync(self):
        result = sync_catalog(self.store, self.model, self.products)
        return {"input_items": len(self.products), "indexed_items": result["indexed"],
                "skipped_items": result["skipped"], "batch_sizes": result["batches"],
                "catalog_size": len(self.products)}

    def search(self, keyword, semantic=None, *, category=None, budget=None, k=5):
        saved = catalog_fingerprints(self.store, self.products)
        products = {pid: row for pid, row in self.products.items()
                    if saved.get(pid) == catalog_fingerprint(self.model, row)
                    and (category is None or row["category"] == category)
                    and (budget is None or row["price"] <= budget)}
        if not products:
            return []
        filters = {}
        if category is not None:
            filters["category"] = category
        if budget is not None:
            filters["price"] = {"$lte": budget}
        ids = sorted(products)
        texts = [catalog_tokens(product_text(products[pid])) for pid in ids]
        bm25 = BM25Okapi(texts)
        vector = self.runtime.embeddings.embed_query(semantic or keyword)
        _, hybrid = ranked_products(self.store, vector, keyword, ids, texts, bm25, filters)
        wanted_codes = set(catalog_tokens(keyword))
        exact = [pid for pid in ids if products[pid]["model_code"].lower() in wanted_codes]
        ordered = list(dict.fromkeys(exact + hybrid))
        return [product_metadata(products[pid]) for pid in ordered[:k]]

    def personalized(self, activity):
        clicks = [self.products[pid]["model_code"] for pid in activity.clicked_product_ids[-3:] if pid in self.products]
        activity_data = json.dumps({"question": activity.question, "recent_searches": activity.recent_searches[-3:],
                                    "clicked_models": clicks, "budget": activity.budget,
                                    "category": activity.category}, ensure_ascii=False)
        queries = self._structured(RewrittenQueryOutput,
            "상품 검색 질의를 작성한다. keyword_query에는 실제 모델코드와 핵심어, semantic_query에는 자연어 조건을 포함한다. 예산과 필수 조건을 지어내지 않는다.",
            activity_data)
        candidates = self.search(queries.keyword_query, queries.semantic_query,
                                 category=activity.category, budget=activity.budget, k=20)
        if not candidates:
            return {"queries": queries.model_dump(), "reranker": "structured_model", "items": []}
        payload = json.dumps({"activity": json.loads(activity_data), "candidates": [
            dict(index=i, model_code=item.model_code, spec=item.spec, price=item.price)
            for i, item in enumerate(candidates)]}, ensure_ascii=False)
        ranking = self._structured(RerankOutput,
            "사용자 요구 사항과 각 상품의 사양·예산을 대조한다. 관련 순서로 기존 0부터 시작하는 후보 번호를 최대 5개 반환한다.",
            payload)
        indices = list(dict.fromkeys(i for i in ranking.candidate_indices if 0 <= i < len(candidates)))[:5]
        if not indices:
            raise SharedException("추천 후보와 재정렬 결과를 연결할 수 없습니다.", status_code=502,
                                  error_code="INVALID_RERANK")
        return {"queries": queries.model_dump(), "reranker": "structured_model",
                "items": [self._recommendation(candidates[i], activity) for i in indices]}

    def _structured(self, schema, instruction, payload):
        try:
            result = self.runtime.chat.with_structured_output(schema).invoke([
                ("system", instruction), ("human", payload)])
            return schema.model_validate(result)
        except Exception:
            raise SharedException("추천 모델의 구조화 응답을 처리할 수 없습니다.", status_code=502,
                                  error_code="RECOMMENDATION_MODEL_FAILED") from None

    @staticmethod
    def _recommendation(item, activity):
        signals = ["요청한 상품 조건과 사양을 대조했습니다."]
        if item.product_id in activity.clicked_product_ids:
            signals.append("최근 클릭한 상품입니다.")
        history = set(catalog_tokens(" ".join(activity.recent_searches[-3:])))
        if history.intersection(catalog_tokens(f"{item.name} {item.model_code} {item.spec}")):
            signals.append("최근 검색어와 일치하는 사양 또는 모델이 있습니다.")
        if activity.budget is not None:
            signals.append(f"등록 가격이 예산 {activity.budget:,.0f}원 이내입니다.")
        return {**item.model_dump(), "spec_summary": " ".join(item.spec.split()), "reason": " ".join(signals)}


class Catalog:
    def __init__(self, store):
        self.store = store
        self.items = {}
        self.hashes = {}

    @staticmethod
    def text(item):
        return f"{item.name} {item.model_code} {item.category} {item.description} {item.spec}"

    def sync(self, items):
        pending, seen, skipped = [], set(), 0
        for item in items:
            digest = hashlib.sha256(json.dumps(item.model_dump(), ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            if item.product_id in seen or self.hashes.get(item.product_id) == digest:
                skipped += 1
                continue
            seen.add(item.product_id)
            pending.append((item, digest))
        batch_sizes = []
        for offset in range(0, len(pending), 100):
            batch = pending[offset:offset + 100]
            self.store.add_documents([Document(page_content=self.text(item), metadata=item.model_dump())
                                      for item, _ in batch], ids=[item.product_id for item, _ in batch])
            for item, digest in batch:
                self.items[item.product_id] = item
                self.hashes[item.product_id] = digest
            batch_sizes.append(len(batch))
        return {"input_items": len(items), "indexed_items": len(pending), "skipped_items": skipped,
                "batch_sizes": batch_sizes, "catalog_size": len(self.items)}

    def search(self, keyword, semantic=None, *, category=None, budget=None, k=5, vector_only=False):
        eligible = {key: item for key, item in self.items.items()
                    if (category is None or item.category == category) and (budget is None or item.price <= budget)}
        if not eligible:
            return []
        docs = list(eligible.values())
        tokens = [tokenize(self.text(item)) or ["__empty__"] for item in docs]
        query = tokenize(keyword)
        bm25 = BM25Okapi(tokens).get_scores(query)
        lexical = sorted((i for i in range(len(docs)) if set(query) & set(tokens[i])),
                         key=lambda i: (-bm25[i], docs[i].product_id))
        bm_ids = [docs[i].product_id for i in lexical][:20]
        vector_hits = self.store.similarity_search_with_score(semantic or keyword, k=20,
            filter=lambda doc: doc.metadata["product_id"] in eligible)
        vector_ids = [doc.metadata["product_id"] for doc, score in vector_hits if score > 0]
        ordered = vector_ids if vector_only else weighted_rrf([bm_ids, vector_ids])
        return [eligible[key] for key in ordered[:k]]

    def rewrite_activity(self, activity):
        clicked = [self.items[key] for key in activity.clicked_product_ids if key in self.items]
        keyword = " ".join([activity.question, *activity.recent_searches[-3:],
                            *(item.model_code for item in clicked[-3:])])
        semantic = (f"요청: {activity.question}; 최근 검색: {' / '.join(activity.recent_searches[-3:])}; "
                    f"관심 항목: {' / '.join(item.name for item in clicked[-3:])}; 예산: {activity.budget}")
        return RewrittenQueryOutput(keyword_query=keyword, semantic_query=semantic)

    def personalized(self, activity):
        queries = self.rewrite_activity(activity)
        candidates = self.search(queries.keyword_query, queries.semantic_query,
                                 category=activity.category, budget=activity.budget, k=20)
        wanted = set(tokenize(activity.question))
        # 1단계는 RRF, 2단계는 모의 활동/코드 적합성 규칙. 실제 LLM/cross-encoder가 아님.
        ranked = sorted(enumerate(candidates), key=lambda pair: (
            -int(pair[1].model_code.lower() in activity.question.lower()),
            -len(wanted & set(tokenize(self.text(pair[1])))), pair[0]))
        selection = RerankOutput(candidate_indices=[i for i, _ in ranked[:5]])
        return {"queries": queries.model_dump(), "reranker": "offline_rule_based",
                "items": [{**item.model_dump(), "spec_summary": item.spec.replace("\n", " "),
                           "reason": f"요청: {activity.question}; 최근검색: {activity.recent_searches[-3:]}; "
                                     f"클릭: {activity.clicked_product_ids[-3:]}; 예산 상한: {activity.budget}. 가상 후보입니다."}
                          for item in [candidates[i] for i in selection.candidate_indices]]}
