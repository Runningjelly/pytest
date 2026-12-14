def chunk_text(text, chunk_size=100, overlap=20):
    # 分隔符优先级：段落、换行、中文句末标点、逗号、空格，最后硬切
    separators = ["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]

    def _split(text, sep_index):
        if sep_index >= len(separators):
            return [text]

        sep = separators[sep_index]
        if sep == "":
            # 没有可用分隔符，按字符硬切
            return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

        parts = text.split(sep)
        final_part = []
        for part in parts:
            if part.strip():
                # 恢复分隔符，避免丢失语义隔断
                final_part.append(part + sep)

        result = []
        for part in final_part:
            if len(part) > chunk_size:
                result.extend(_split(part, sep_index + 1))
            else:
                result.append(part)
        return result

    raw_chunks = _split(text, 0)

    chunks = []
    current_chunk = ""
    for part in raw_chunks:
        if len(current_chunk) + len(part) > chunk_size and current_chunk:
            chunks.append(current_chunk)
            # 取末尾 overlap 字符作为重叠
            current_chunk = current_chunk[-overlap:] + part
        else:
            current_chunk += part

    if current_chunk.strip():
        chunks.append(current_chunk)
    return chunks
