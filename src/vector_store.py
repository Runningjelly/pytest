import numpy as np
from sentence_transformers import SentenceTransformer

class SimpleVectorStore:
    def __init__(self):
        # 把模型作为类的属性，这样 add 和 search 都能直接用 self.model
        print("加载向量模型...")
        self.model = SentenceTransformer('BAAI/bge-small-zh-v1.5')
        self.texts = []
        self.vectors = []

    def add(self, texts):
        """把文本列表变成向量并存入库中"""
        embeddings = self.model.encode(texts)
        for text, vec in zip(texts, embeddings):
            self.texts.append(text)
            self.vectors.append(vec)

    def search(self, query, top_k=2):
        """搜索最相似的 top_k 个文本"""
        query_vec = self.model.encode(query)
        
        scores = []
        for vec in self.vectors:
            dot_product = np.dot(query_vec, vec)
            norm1 = np.linalg.norm(query_vec)
            norm2 = np.linalg.norm(vec)
            sim = dot_product / (norm1 * norm2) if norm1 and norm2 else 0.0
            scores.append(sim)
            
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append((self.texts[idx], scores[idx]))
            
        return results