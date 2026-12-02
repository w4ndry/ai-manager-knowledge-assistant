import os

import streamlit as st
from dotenv import load_dotenv

from rag.chunking import chunk_documents
from rag.embedding import embed_chunks
from rag.ingestion import extract_pdf_text

load_dotenv()

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

st.set_page_config(page_title="AI Manager Knowledge Assistant", page_icon="📚")

st.title("AI Manager Knowledge Assistant")
st.subheader("Document Upload")

uploaded_files = st.file_uploader(
    "Upload company documents", type=["pdf"], accept_multiple_files=True
)

if uploaded_files and st.button("Process Documents"):
    documents = []

    # Step 1: Text extraction
    for uploaded_file in uploaded_files:
        extracted_pages = extract_pdf_text(uploaded_file, uploaded_file.name)

        documents.extend(extracted_pages)

    # Step 2: Text chunking
    chunks = chunk_documents(
        documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    if chunks:
        with st.spinner("Generating embeddings..."):
            embedded_chunks = embed_chunks(chunks)

        st.session_state["embedded_chunks"] = embedded_chunks

        st.success("Embeddings generated successfully!")

        st.write("Total embeddings:", len(embedded_chunks))

        st.write("Embedding dimensions:", len(embedded_chunks[0]["embedding"]))

        st.subheader("Embedding Preview")

        st.json(
            {
                "metadata": embedded_chunks[0]["metadata"],
                "embedding_preview": embedded_chunks[0]["embedding"][:10],
            }
        )

    st.success("Document processing completed!")

    col1, col2, col3 = st.columns(3)

    col1.metric("Documents", len(uploaded_files))
    col2.metric("Extracted Pages", len(documents))
    col3.metric("Total Chunks", len(chunks))

    st.subheader("Chunk Preview")

    for chunk in chunks:
        metadata = chunk["metadata"]

        with st.expander(metadata["chunk_id"]):
            st.json(metadata)
            st.write(chunk["text"])
