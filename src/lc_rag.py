# src/lc_rag.py
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

class LangChainRAG:
    def __init__(self, file_path="testdata/sample.txt"):
        # 1. 加载与切分
        loader = TextLoader(file_path, encoding="utf-8")
        docs = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=50, chunk_overlap=10,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        )
        splits = text_splitter.split_documents(docs)

        # 2. 向量化并存入内存 Chroma（避免生成实体文件）BAAI
        embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
        self.vectorstore = Chroma.from_documents(splits, embeddings)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 2})

        # 3. 构建链
        prompt = ChatPromptTemplate.from_template("""你是一个严谨的助手。请严格根据下面提供的参考资料回答用户问题。
        如果参考资料中没有答案，请直接回答“根据已有资料无法回答”，绝不允许编造。
        参考资料：
        {context}
        用户问题: {question}
        回答:""")

        llm = ChatOpenAI(
            model="deepseek-chat",
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com/v1",
            temperature=0.1,
        )

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        self.chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

    def ask(self, question):
        return self.chain.invoke(question)