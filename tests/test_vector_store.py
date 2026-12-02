from rag.vector_store import get_collection

collection = get_collection()

print("Total chunks:", collection.count())

results = collection.get(limit=1, include=["documents", "metadatas", "embeddings"])

print("IDs:", results["ids"])
print("Documents:", results["documents"])
print("Metadata:", results["metadatas"])

if results["ids"]:
    print("Embedding dimensions:", len(results["embeddings"][0]))
