import os

import streamlit as st
from dotenv import load_dotenv

from rag.chunking import chunk_documents
from rag.citation import extract_citations
from rag.context import build_context
from rag.embedding import embed_chunks, embed_query
from rag.generation import generate_answer
from rag.ingestion import extract_pdf_text
from rag.prompt import build_prompt
from rag.vector_store import (
    count_documents,
    similarity_search,
    store_embeddings,
)

load_dotenv()

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

st.set_page_config(
    page_title="AI Manager Knowledge Assistant",
    page_icon="📚",
)

st.title("AI Manager Knowledge Assistant")
st.subheader("Document Upload")

uploaded_files = st.file_uploader(
    "Upload company documents",
    type=["pdf"],
    accept_multiple_files=True,
)

# Initialize session state
if "documents" not in st.session_state:
    st.session_state["documents"] = []

if "chunks" not in st.session_state:
    st.session_state["chunks"] = []

if "embedded_chunks" not in st.session_state:
    st.session_state["embedded_chunks"] = []

if "stored_count" not in st.session_state:
    st.session_state["stored_count"] = 0


# Process Documents
if st.button("Process Documents", disabled=not uploaded_files):
    # Reset session state
    st.session_state["documents"] = []
    st.session_state["chunks"] = []
    st.session_state["embedded_chunks"] = []
    st.session_state["stored_count"] = 0

    try:
        documents = []

        # Step 1: Text extraction
        with st.spinner("Extracting PDF text..."):
            for uploaded_file in uploaded_files:
                extracted_pages = extract_pdf_text(
                    uploaded_file,
                    uploaded_file.name,
                )

                documents.extend(extracted_pages)

        st.session_state["documents"] = documents

        st.success("Text extraction completed!")

        # Step 2: Text chunking
        with st.spinner("Splitting documents into chunks..."):
            chunks = chunk_documents(
                documents,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )

        st.session_state["chunks"] = chunks

        if not chunks:
            st.warning("No chunks generated.")

        else:
            st.success("Text chunking completed!")

            # Step 3: Generate embeddings
            with st.spinner("Generating embeddings..."):
                embedded_chunks = embed_chunks(chunks)

            st.session_state["embedded_chunks"] = embedded_chunks

            if not embedded_chunks:
                st.warning("No embeddings generated.")

            else:
                st.success("Embeddings generated successfully!")

                # Step 4: Store embeddings
                with st.spinner("Storing embeddings..."):
                    print("[DEBUG] Starting store embeddings")
                    print("[DEBUG] Total embeddings:", len(embedded_chunks))
                    print("[DEBUG] Count before:", count_documents())

                    stored_count = store_embeddings(embedded_chunks)

                    print("[DEBUG] Stored count:", stored_count)
                    print("[DEBUG] Count after:", count_documents())

                st.session_state["stored_count"] = stored_count

                st.success(
                    f"Successfully stored {stored_count} chunks in Vector Database!"
                )

                st.success("Document processing completed!")

    except Exception as e:
        st.error("Document processing failed.")
        st.exception(e)


# Get data from session state
documents = st.session_state["documents"]
chunks = st.session_state["chunks"]
embedded_chunks = st.session_state["embedded_chunks"]
stored_count = st.session_state["stored_count"]


# Processing Summary
if documents:
    st.subheader("Processing Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Documents",
        len({doc["metadata"]["source"] for doc in documents}),
    )

    col2.metric("Extracted Pages", len(documents))
    col3.metric("Total Chunks", len(chunks))
    col4.metric("Stored Chunks", stored_count)


# Embedding Preview
if embedded_chunks:
    st.subheader("Embedding Preview")

    st.write(
        "Total embeddings:",
        len(embedded_chunks),
    )

    st.write(
        "Embedding dimensions:",
        len(embedded_chunks[0]["embedding"]),
    )

    st.json(
        {
            "metadata": embedded_chunks[0]["metadata"],
            "embedding_preview": embedded_chunks[0]["embedding"][:10],
        }
    )


# Vector Database Summary
st.subheader("Vector Database")

try:
    st.metric(
        "Total chunks in Vector Database",
        count_documents(),
    )

except Exception as e:
    st.error("Failed to read Vector Database.")
    st.exception(e)


# Chunk Preview
if chunks:
    st.subheader("Chunk Preview")

    for chunk in chunks:
        metadata = chunk["metadata"]

        with st.expander(metadata["chunk_id"]):
            st.json(metadata)
            st.write(chunk["text"])

st.divider()

st.subheader("Ask a Question")

question = st.text_input("Ask anything about company documents")

if st.button("Ask"):
    if not question.strip():
        st.warning("Please enter a question.")

    elif count_documents() == 0:
        st.warning("Please process documents first.")

    else:
        with st.spinner("Generating answer..."):
            try:
                # Step 1: Query Embedding
                query_embedding = embed_query(question)

                # Step 2: Similarity Search
                retrieved_chunks = similarity_search(
                    query_embedding=query_embedding,
                    top_k=3,
                )

                if not retrieved_chunks:
                    st.warning("No documents found.")

                else:
                    # Step 3: Context Construction
                    context = build_context(retrieved_chunks)

                    # Step 4: Prompt Construction
                    messages = build_prompt(
                        question=question,
                        context=context,
                    )

                    # Step 5: LLM Answer Generation
                    answer = generate_answer(messages)

                    try:
                        citations = extract_citations(
                            answer=answer,
                            retrieved_chunks=retrieved_chunks,
                        )

                    except ValueError as error:
                        st.error(f"Citation validation failed: {error}")

                    else:
                        # Display answer
                        st.subheader("Answer")
                        st.markdown(answer)

                        # Display sources
                        st.subheader("Sources")

                        if citations:
                            for citation in citations:
                                source_number = citation["source_number"]
                                source = citation["source"]
                                page = citation["page"]

                                st.markdown(f"**[Source {source_number}]**")
                                st.text(f"Document: {source}")
                                st.text(f"Page: {page}")

                        else:
                            st.info("No sources were cited.")

                        # Debug information
                        with st.expander("Debug: Source Citations"):
                            st.json(citations)

            except Exception as error:
                st.error(f"Failed to generate answer: {error}")
