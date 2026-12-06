import logging

import streamlit as st

st.set_page_config(
    page_title="AI Manager Knowledge Assistant",
    page_icon="📚",
)

logger = logging.getLogger(__name__)


# Load and validate configuration
try:
    from rag.config import (
        AUTO_BOOTSTRAP_ENABLED,
        CHUNK_OVERLAP,
        CHUNK_SIZE,
        TOP_K,
        validate_config,
    )

    validate_config()

except ValueError:
    st.error(
        "Invalid or missing application configuration. "
        "Please contact the administrator."
    )

    st.stop()

from pathlib import Path

from rag.bootstrap import bootstrap_database
from rag.chunking import chunk_documents
from rag.citation import extract_citations
from rag.context import build_context
from rag.embedding import embed_chunks, embed_query
from rag.generation import generate_answer
from rag.ingestion import (
    MAX_FILE_SIZE_MB,
    PDFValidationError,
    extract_pdf_text,
)
from rag.prompt import build_prompt
from rag.vector_store import (
    count_documents,
    similarity_search,
    store_embeddings,
)

st.title("AI Manager Knowledge Assistant")


# Initialize demo knowledge base
if AUTO_BOOTSTRAP_ENABLED:
    try:
        if count_documents() == 0:
            with st.spinner("Initializing sample knowledge base..."):
                initialized_count = bootstrap_database()

            if initialized_count > 0:
                st.success("Sample knowledge base initialized successfully!")

    except Exception:
        logger.exception("Database bootstrap failed.")

        st.error(
            "Unable to initialize the sample knowledge base. "
            "Please contact the administrator."
        )

        st.stop()


st.subheader("Document Upload")

# Download Sample Documents
with st.expander("Download Sample PDFs", expanded=True):
    st.caption(
        "Download these fictional company documents, "
        "then upload them below to test document "
        "processing and question answering."
    )

    sample_dir = Path(__file__).resolve().parent / "sample_documents"

    sample_files = (
        ("Company SOP", "01_Company_SOP.pdf"),
        ("Employee Leave Policy", "02_Employee_Leave_Policy.pdf"),
        ("Employee Handbook", "03_Employee_Handbook.pdf"),
    )

    for label, filename in sample_files:
        try:
            pdf_data = (sample_dir / filename).read_bytes()

        except OSError:
            logger.warning(
                "Sample PDF unavailable: %s",
                filename,
            )
            st.warning(f"{label} is currently unavailable.")
            continue

        st.download_button(
            label=f"Download {label} (PDF)",
            data=pdf_data,
            file_name=filename,
            mime="application/pdf",
            key=f"download_sample_{filename}",
            on_click="ignore",
        )

uploaded_files = st.file_uploader(
    "Upload company documents",
    type=["pdf"],
    accept_multiple_files=True,
    help=(f"Only PDF files are allowed. Maximum {MAX_FILE_SIZE_MB} MB per file."),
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


def process_documents(uploaded_files):
    # Reset session state
    st.session_state["documents"] = []
    st.session_state["chunks"] = []
    st.session_state["embedded_chunks"] = []
    st.session_state["stored_count"] = 0

    documents = []
    successful_files = []
    failed_files = []

    try:
        # Step 1: Text extraction
        with st.spinner("Extracting PDF text..."):
            for uploaded_file in uploaded_files:
                filename = uploaded_file.name

                try:
                    # Validate file size
                    if uploaded_file.size == 0:
                        st.error(f"{filename} is an empty file.")
                        failed_files.append(filename)
                        continue

                    # Extract PDF text
                    uploaded_file.seek(0)

                    extracted_pages = extract_pdf_text(
                        uploaded_file,
                        filename,
                    )

                    # Filter pages without extractable text
                    valid_pages = [
                        page
                        for page in (extracted_pages or [])
                        if (page.get("text") or "").strip()
                    ]

                    # Validate extracted text
                    if not valid_pages:
                        st.error(
                            f"No extractable text found in {filename}. "
                            "The PDF may be blank or image-based."
                        )

                        failed_files.append(filename)
                        continue

                    documents.extend(valid_pages)
                    successful_files.append(filename)

                except PDFValidationError as error:
                    st.error(f"{filename}: {error}")
                    failed_files.append(filename)

                except Exception:
                    logger.exception(
                        "Failed to extract PDF: %s",
                        filename,
                    )

                    st.error(
                        f"Unable to read {filename}. Please upload a valid PDF file."
                    )

                    failed_files.append(filename)

        # Stop processing if all files are invalid
        if not documents:
            if len(uploaded_files) > 1:
                st.error("None of the uploaded documents could be processed.")

            return

        st.success(f"Text extracted from {len(successful_files)} file(s).")

        # Step 2: Text chunking
        with st.spinner("Splitting documents into chunks..."):
            chunks = chunk_documents(
                documents,
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
            )

        if not chunks:
            st.error("No chunks generated. Processing stopped.")
            return

        st.success("Text chunking completed!")

        # Step 3: Generate embeddings
        with st.spinner("Generating embeddings..."):
            embedded_chunks = embed_chunks(chunks)

        if not embedded_chunks:
            st.error("No embeddings generated. Processing stopped.")
            return

        if len(embedded_chunks) != len(chunks):
            st.error("Some chunks could not be embedded.")
            return

        st.success("Embeddings generated successfully!")

        # Step 4: Store embeddings
        with st.spinner("Storing embeddings..."):
            stored_count = store_embeddings(embedded_chunks)

        if not stored_count:
            st.warning(
                "No chunks were reported as stored. Please check the Vector Database."
            )
            return

        # Update session state
        st.session_state["documents"] = documents
        st.session_state["chunks"] = chunks
        st.session_state["embedded_chunks"] = embedded_chunks
        st.session_state["stored_count"] = stored_count

        if stored_count != len(embedded_chunks):
            st.warning(
                f"Only {stored_count} of "
                f"{len(embedded_chunks)} chunks were reported as stored."
            )
            return

        st.success(f"Successfully stored {stored_count} chunks in Vector Database!")

        # Final processing status
        if failed_files:
            st.warning(
                f"Processing completed: "
                f"{len(successful_files)} of "
                f"{len(uploaded_files)} files processed. "
                f"{len(failed_files)} file(s) skipped."
            )

        else:
            st.success("Document processing completed!")

    except Exception:
        logger.exception("Document processing failed.")

        st.error("Document processing failed. Please try again.")


# Process Documents
if st.button("Process Documents", disabled=not uploaded_files):
    process_documents(uploaded_files)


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

except Exception:
    logger.exception("Failed to read Vector Database.")
    st.error("Failed to read Vector Database.")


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

    else:
        try:
            if count_documents() == 0:
                st.warning("Please process documents first.")

            else:
                with st.spinner("Generating answer..."):
                    # Step 1: Query Embedding
                    query_embedding = embed_query(question)

                    # Step 2: Similarity Search
                    retrieved_chunks = similarity_search(
                        query_embedding=query_embedding,
                        top_k=TOP_K,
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
                            # Step 6: Source Citation
                            citations = extract_citations(
                                answer=answer,
                                retrieved_chunks=retrieved_chunks,
                            )

                        except ValueError:
                            logger.exception("Citation validation failed.")

                            st.error(
                                "Unable to validate answer sources. Please try again."
                            )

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

        except Exception:
            logger.exception("Failed to generate answer.")

            st.error("Failed to generate answer. Please try again.")
