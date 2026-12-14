import sys
import os

from src.loader import load_document
from src.splitter import chunk_text
from src.vector_store import SimpleVectorStore
from src.prompt import build_prompt
from src.generator import generate_answer
from src.hybrid_retriever import HybridRetriever

# 用字典存全局状态，避开 global 语法警告
RAG_APP = {"ask": None}

def init_manual(path):
    print("正在初始化 [手写引擎 (混合检索版)]...")
    text = load_document(path)
    chunks = chunk_text(text, chunk_size=50, overlap=10)
    
    # 2. 这里替换掉原来的 SimpleVectorStore
    # 原代码：
    # store = SimpleVectorStore()
    # store.add(chunks)
    
    # 新代码：
    retriever = HybridRetriever(chunks)
    
    def ask_func(question):
        # 3. 这里把 store.search 换成 retriever.search
        results = retriever.search(question, top_k=2)
        
        # 下面的逻辑保持不变
        retrieved_texts = [text for text, score in results]
        final_prompt = build_prompt(question, retrieved_texts)
        return generate_answer(final_prompt)
        
    return ask_func

def init_langchain(path):
    print("正在初始化 [LangChain 引擎]...")
    from src.lc_rag import LangChainRAG
    lc_rag = LangChainRAG(path)
    return lc_rag.ask

if __name__ == "__main__":
    engine = "manual"
    if "--engine" in sys.argv:
        idx = sys.argv.index("--engine")
        engine = sys.argv[idx + 1]

    path = "testdata/sample.txt"
    
    if engine == "manual":
        RAG_APP["ask"] = init_manual(path)
    elif engine == "lc":
        RAG_APP["ask"] = init_langchain(path)
    else:
        raise ValueError("不支持的引擎，请选 manual 或 lc")

    query = "退款需要几天？"
    print(f"\n用户提问: {query}")
    print(f"AI 回答: {RAG_APP['ask'](query)}")