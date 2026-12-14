def build_prompt(question, retrieved_chunks):
    """
    把问题和检索到的文本块拼成大模型能看懂的 Prompt
    """
    # 1. 把检索到的多个文本块用换行符拼起来，加上序号标记
    context = ""
    for i, chunk in enumerate(retrieved_chunks):
        context += f"[片段 {i+1}]: {chunk}\n\n"

    # 2. 构造系统提示词（告诉模型它是谁、该怎么做）
    system_prompt = """你是一个严谨的助手。请严格根据下面提供的参考资料回答用户问题。
    如果参考资料中没有答案，请直接回答“根据已有资料无法回答”，绝不允许编造。

    参考资料：
    {context}
    """.format(context=context)

    # 3. 把问题放进模板
    final_prompt = f"{system_prompt}\n用户问题: {question}\n回答:"
    
    return final_prompt