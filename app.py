import streamlit as st

from rag.ingestion import extract_pdf_text

st.set_page_config(page_title="AI Manager Knowledge Assistant", page_icon="📚")

st.title("AI Manager Knowledge Assistant")
st.subheader("Document Upload")

uploaded_files = st.file_uploader(
    "Upload company documents", type=["pdf"], accept_multiple_files=True
)

if st.button("Process Documents", disabled=not uploaded_files):
    for uploaded_file in uploaded_files:
        try:
            documents = extract_pdf_text(
                pdf_file=uploaded_file, file_name=uploaded_file.name
            )

            if not documents:
                st.warning(f"No text found in {uploaded_file.name}")
                continue

            st.success(f"{uploaded_file.name}: {len(documents)} pages extracted.")

            for document in documents:
                page = document["metadata"]["page"]

                with st.expander(f"{uploaded_file.name} - Page {page}"):
                    st.text(document["text"])

        except Exception as error:
            st.error(f"Failed to process {uploaded_file.name}: {error}")
