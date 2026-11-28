import hashlib
import json

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from shared.core.vector_store import tokenize
from shared.models import RewrittenQueryOutput, RerankOutput


def weighted_rrf(lists, weights=(0.5, 0.5), c=60):
    scores = {}
    for ids, weight in zip(lists, weights):
        for rank, key in enumerate(dict.fromkeys(ids), 1):
            scores[key] = scores.get(key, 0) + weight / (c + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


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
