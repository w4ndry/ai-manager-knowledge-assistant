def build_context(retrieved_chunks: list[dict]) -> str:
    if not retrieved_chunks:
        return ""

    context_parts = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        text = chunk["text"]
        metadata = chunk["metadata"]

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "Unknown")

        context_part = (
            f"[Source {index}]\nDocument: {source}\nPage: {page}\nContent:\n{text}"
        )

        context_parts.append(context_part)

    return "\n\n---\n\n".join(context_parts)
