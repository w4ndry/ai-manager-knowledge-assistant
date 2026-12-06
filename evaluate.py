import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from rag.citation import extract_citations
from rag.context import build_context
from rag.embedding import embed_query
from rag.generation import generate_answer
from rag.prompt import build_prompt
from rag.vector_store import count_documents, similarity_search

TOP_K = int(os.getenv("TOP_K", "3"))

DATASET_PATH = Path(__file__).resolve().parent / "evaluation" / "test_dataset.json"

ABSTENTION_PHRASES = [
    "not available",
    "not provided",
    "not mentioned",
    "not specified",
    "not stated",
    "not listed",
    "not included",
    "not covered",
    "not enough information",
    "insufficient information",
    "does not contain",
    "do not contain",
    "does not specify",
    "do not specify",
    "does not state",
    "do not state",
    "does not mention",
    "do not mention",
    "cannot answer",
    "cannot determine",
    "could not find",
    "could not determine",
    "not found",
    "no information about",
    "no information regarding",
]


def normalize_text(text: str) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        " ",
        text.lower(),
    ).strip()


def matches_source(source: str, expected_source: str) -> bool:
    return normalize_text(expected_source) in normalize_text(source)


def evaluate_retrieval(retrieved_chunks, expected_source):
    return any(
        matches_source(
            chunk["metadata"]["source"],
            expected_source,
        )
        for chunk in retrieved_chunks
    )


def evaluate_answer(answer, expected_keywords):
    normalized_answer = normalize_text(answer)

    return all(
        normalize_text(keyword) in normalized_answer for keyword in expected_keywords
    )


def evaluate_citations(
    citations,
    expected_source,
    allowed_citations=None,
):
    allowed_citations = allowed_citations or []

    if expected_source is None:
        if not citations:
            return True

        return all(
            any(
                citation["source"] == allowed["source"]
                and citation["page"] == allowed["page"]
                for allowed in allowed_citations
            )
            for citation in citations
        )

    return any(
        matches_source(
            citation["source"],
            expected_source,
        )
        for citation in citations
    )


def evaluate_abstention(answer):
    normalized_answer = normalize_text(answer)

    return any(
        normalize_text(phrase) in normalized_answer for phrase in ABSTENTION_PHRASES
    )


def run_test_case(test_case):
    question = test_case["question"]
    expected_source = test_case["expected_source"]
    expected_keywords = test_case["expected_keywords"]
    expected_abstention = test_case["expected_abstention"]

    start_time = time.perf_counter()

    # Step 1: Query Embedding
    query_embedding = embed_query(question)

    # Step 2: Similarity Search
    retrieved_chunks = similarity_search(
        query_embedding=query_embedding,
        top_k=TOP_K,
    )

    # Step 3: Context Construction
    context = build_context(retrieved_chunks)

    # Step 4: Prompt Construction
    messages = build_prompt(
        question=question,
        context=context,
    )

    # Step 5: LLM Answer Generation
    answer = generate_answer(messages)

    # Step 6: Source Citation
    citations = extract_citations(
        answer,
        retrieved_chunks,
    )

    latency = time.perf_counter() - start_time

    # Step 7: Evaluation
    checks = {}

    if expected_abstention:
        checks["abstention"] = evaluate_abstention(answer)

    else:
        checks["retrieval"] = evaluate_retrieval(
            retrieved_chunks,
            expected_source,
        )

        checks["unexpected_abstention"] = not evaluate_abstention(answer)

        if expected_keywords:
            checks["answer"] = evaluate_answer(
                answer,
                expected_keywords,
            )

    checks["citation"] = evaluate_citations(
        citations,
        expected_source,
        test_case.get("allowed_citations", []),
    )

    return {
        "id": test_case["id"],
        "question": question,
        "answer": answer,
        "retrieved_sources": [
            chunk["metadata"]["source"] for chunk in retrieved_chunks
        ],
        "citations": citations,
        "checks": checks,
        "passed": all(checks.values()),
        "latency": latency,
    }


def main():
    print("=" * 60)
    print("RAG EVALUATION")
    print(f"Top-K: {TOP_K}")
    print("=" * 60)

    if count_documents() == 0:
        print("Vector database is empty.")
        print("Please process company documents first.")
        return

    with open(DATASET_PATH, encoding="utf-8") as file:
        test_cases = json.load(file)

    if not test_cases:
        print("Evaluation dataset is empty.")
        return

    results = []
    errors = 0

    for test_case in test_cases:
        print("\n" + "=" * 60)
        print(f"Test Case: {test_case['id']}")
        print(f"Question: {test_case['question']}")

        try:
            result = run_test_case(test_case)
            results.append(result)

            print(f"\nAnswer: {result['answer']}")
            print(f"Retrieved Sources: {result['retrieved_sources']}")
            print(f"Citations: {result['citations']}")

            for metric, passed in result["checks"].items():
                status = "PASS" if passed else "FAIL"
                print(f"{metric}: {status}")

            status = "PASS" if result["passed"] else "FAIL"

            print(f"Latency: {result['latency']:.2f}s")
            print(f"Result: {status}")

        except Exception as error:
            errors += 1
            print(f"Result: ERROR - {error}")

    total = len(test_cases)
    passed = sum(result["passed"] for result in results)
    failed = total - passed - errors

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Errors: {errors}")
    print(f"Pass Rate: {passed / total * 100:.2f}%")

    metrics = [
        "retrieval",
        "answer",
        "citation",
        "abstention",
    ]

    for metric in metrics:
        values = [
            result["checks"][metric] for result in results if metric in result["checks"]
        ]

        if values:
            score = sum(values) / len(values) * 100
            print(f"{metric}: {score:.2f}%")

    if results:
        average_latency = sum(result["latency"] for result in results) / len(results)

        print(f"Average Latency: {average_latency:.2f}s")


if __name__ == "__main__":
    main()
