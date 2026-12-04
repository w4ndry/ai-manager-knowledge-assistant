import os

import chromadb
from dotenv import load_dotenv

load_dotenv()

CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./data/chroma_db")

CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "company_knowledge")


def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_DB_PATH)


def get_collection():
    client = get_chroma_client()

    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )

    return collection


def store_embeddings(embedded_chunks: list[dict]) -> int:
    print("[DEBUG] Store embeddings called")
    print("[DEBUG] Total embedded chunks:", len(embedded_chunks))

    if not embedded_chunks:
        print("[DEBUG] Embedded chunks is empty")
        return 0

    collection = get_collection()

    print("[DEBUG] Collection:", collection.name)
    print("[DEBUG] Count before:", collection.count())

    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for chunk in embedded_chunks:
        ids.append(chunk["metadata"]["chunk_id"])
        embeddings.append(chunk["embedding"])
        documents.append(chunk["text"])
        metadatas.append(chunk["metadata"])

    print("[DEBUG] Total IDs:", len(ids))
    print("[DEBUG] Embedding dimensions:", len(embeddings[0]))

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    print("[DEBUG] Count after:", collection.count())

    return len(ids)


def count_documents() -> int:
    collection = get_collection()
    return collection.count()


def similarity_search(
    query_embedding: list,
    top_k: int = 3,
) -> list[dict]:

    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")

    collection = get_collection()

    total_documents = collection.count()

    if total_documents == 0:
        return []

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, total_documents),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    retrieved_chunks = []

    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]

        retrieved_chunks.append(
            {
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": distance,
                "similarity": 1 - distance,
            }
        )

    return retrieved_chunks
