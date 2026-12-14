import numpy as np
from rank_bm25 import BM25Okapi
from src.vector_store import SimpleVectorStore
from src.reranker import Reranker # 新增
import jieba

class HybridRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vector_store = SimpleVectorStore()
        self.vector_store.add(chunks)  

        tokenized_corpus = [list(jieba.cut(chunk)) for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        
        # 初始化 Reranker
        self.reranker = Reranker()

    def search(self, query, top_k=2):
        # 【第一阶段：粗排召回】
        # 为了给 Reranker 足够的候选，我们把检索数量放大，比如召回 5 个
        recall_k = 5 
        
        vector_results = self.vector_store.search(query, top_k=recall_k)
        
        tokenized_query = list(jieba.cut(query))
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:recall_k]
        bm25_results = [(self.chunks[idx], bm25_scores[idx]) for idx in bm25_top_indices]

        # RRF 融合
        k = 60
        rrf_scores = {}
        for rank, (text, score) in enumerate(vector_results):
            rrf_scores[text] = rrf_scores.get(text, 0) + 1.0 / (k + rank + 1)
        for rank, (text, score) in enumerate(bm25_results):
            rrf_scores[text] = rrf_scores.get(text, 0) + 1.0 / (k + rank + 1)

        sorted_results = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        # 拿到粗排的 Top-5（不分先后，全交给 Reranker）
        candidates = sorted_results[:recall_k]

        # 【第二阶段：Reranker 精排】
        # 把前 5 个候选交给模型打分，最终只返回 top_k (也就是 2 个)
        final_results = self.reranker.rerank(query, candidates, top_k=top_k)
        
        return final_results