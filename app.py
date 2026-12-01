import os

import streamlit as st
from dotenv import load_dotenv

from rag.chunking import chunk_documents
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
