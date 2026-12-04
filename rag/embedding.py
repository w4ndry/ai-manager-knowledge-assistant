import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Convert a list of texts into embedding vectors."""

    if not texts:
        return []

    if any(not text.strip() for text in texts):
        raise ValueError("Input texts must not be empty.")

    if EMBEDDING_BATCH_SIZE <= 0:
        raise ValueError("Batch size must be positive.")

    client = OpenAI(
        api_key=OPENAI_API_KEY,
        base_url="https://ai.sumopod.com/v1",
    )

    embeddings = []

    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start : start + EMBEDDING_BATCH_SIZE]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL, input=batch, encoding_format="float"
        )

        sorted_data = sorted(response.data, key=lambda item: item.index)

        batch_embeddings = [item.embedding for item in sorted_data]

        embeddings.extend(batch_embeddings)

    return embeddings


def embed_chunks(chunks: list[dict]) -> list[dict]:
    """Generate embeddings while preserving chunk metadata."""

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embed_texts(texts)

    if len(chunks) != len(embeddings):
        raise ValueError("Embedding count mismatch.")

    embedded_chunks = []

    for chunk, embedding in zip(chunks, embeddings):
        embedded_chunks.append({**chunk, "embedding": embedding})

    return embedded_chunks


def embed_query(query: str) -> list:
    if not query.strip():
        raise ValueError("Query cannot be empty")

    client = OpenAI(
        api_key=OPENAI_API_KEY,
        base_url="https://ai.sumopod.com/v1",
    )

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=query,
    )

    return response.data[0].embedding
