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
