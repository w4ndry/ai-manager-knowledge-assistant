from rag.vector_store import get_collection


def main():
    collection = get_collection()

    print(f"Collection name: {collection.name}")
    print(f"Total documents: {collection.count()}")


if __name__ == "__main__":
    main()
