from sentence_transformers import CrossEncoder

class Reranker:
    def __init__(self,model_name="BAAI/bge-reranker-base"):
        print(f"正在加载reranker模型:{model_name}，首次加载需要下载")
        self.model=CrossEncoder(model_name)


    def rerank(self,query,candidates,top_k=2):
        '''query:用户问题
            candidates:混合检索召回的[(文本，分数)]
        '''
        if not candidates:
            return []

        #1，把query和每一个候选文本拼成一对
        pairs=[[query,text]for text,_ in candidates]

        #2.模型打分，分越高越相关
        scores=self.model.predict(pairs)

        #3.把文本和新的分数重新绑定
        rerank_results=[]
        for(text,_),score in zip(candidates,scores):
            rerank_results.append((text,float(score)))

        #4.按新分数，从高到低排序，取top_k
        rerank_results.sort(key=lambda x :x[1],reverse=True)
        return rerank_results[:top_k]
    