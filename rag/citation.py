import re


def extract_citations(
    answer: str,
    retrieved_chunks: list[dict],
) -> list[dict]:

    citations = []

    source_numbers = re.findall(
        r"\[Source (\d+)\]",
        answer,
    )

    unique_source_numbers = dict.fromkeys(int(number) for number in source_numbers)

    for source_number in unique_source_numbers:
        index = source_number - 1

        if not 0 <= index < len(retrieved_chunks):
            raise ValueError(f"Invalid citation: Source {source_number}")

        chunk = retrieved_chunks[index]
        metadata = chunk["metadata"]

        citations.append(
            {
                "source_number": source_number,
                "source": metadata.get("source", "Unknown"),
                "page": metadata.get("page", "Unknown"),
                "chunk_id": chunk["id"],
            }
        )

    return citations
