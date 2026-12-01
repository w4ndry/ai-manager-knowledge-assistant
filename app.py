import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="AI Manager Knowledge Assistant", page_icon="📚", layout="wide"
)

st.title("📚 AI Manager Knowledge Assistant")

st.caption("Ask questions based on company documents.")

if os.getenv("OPENAI_API_KEY"):
    st.success("OpenAI API key configured.")
else:
    st.warning("OpenAI API key is missing.")

st.info("Document ingestion coming next.")
