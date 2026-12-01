import tiktoken


def chunk_documents(
    documents: list[dict], chunk_size: int = 500, chunk_overlap: int = 50
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Chunk overlap must be between 0 and chunk size.")

    encoding = tiktoken.get_encoding("cl100k_base")

    chunks = []
    step = chunk_size - chunk_overlap

    for document in documents:
        text = document["text"]
        metadata = document["metadata"]

        tokens = encoding.encode_ordinary(text)
        chunk_number = 1

        for start in range(0, len(tokens), step):
            end = min(start + chunk_size, len(tokens))

            chunk_tokens = tokens[start:end]
            chunk_text = encoding.decode(chunk_tokens)

            chunk_id = f"{metadata['source']}_p{metadata['page']}_c{chunk_number}"

            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {
                        **metadata,
                        "chunk_id": chunk_id,
                        "token_count": len(chunk_tokens),
                    },
                }
            )

            chunk_number += 1

            if end == len(tokens):
                break

    return chunks
