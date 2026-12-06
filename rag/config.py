import os

from dotenv import load_dotenv

# Load local environment variables
load_dotenv(override=False)


# API Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

OPENAI_BASE_URL = os.getenv(
    "OPENAI_BASE_URL",
    "https://ai.sumopod.com/v1",
)


# Embedding Configuration
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "text-embedding-3-small",
)

EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))


# LLM Configuration
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-5.4-mini")

LLM_MAX_COMPLETION_TOKENS = int(os.getenv("LLM_MAX_COMPLETION_TOKENS", "1000"))

LLM_REASONING_EFFORT = os.getenv(
    "LLM_REASONING_EFFORT",
    "none",
)


# Vector Database Configuration
CHROMA_DB_PATH = os.getenv(
    "CHROMA_DB_PATH",
    "./data/chroma_db",
)

CHROMA_COLLECTION = os.getenv(
    "CHROMA_COLLECTION",
    "company_knowledge",
)

# Database Bootstrap Configuration
AUTO_BOOTSTRAP_ENABLED = (
    os.getenv("AUTO_BOOTSTRAP_ENABLED", "false").strip().lower() == "true"
)

SAMPLE_DOCUMENTS_PATH = os.getenv(
    "SAMPLE_DOCUMENTS_PATH",
    "./sample_documents",
)


# RAG Configuration
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))

CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

TOP_K = int(os.getenv("TOP_K", "5"))


def validate_config() -> None:
    if not OPENAI_API_KEY.strip():
        raise ValueError("OPENAI_API_KEY is not configured.")

    if CHUNK_SIZE <= 0:
        raise ValueError("CHUNK_SIZE must be greater than 0.")

    if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be between 0 and CHUNK_SIZE - 1.")

    if TOP_K <= 0:
        raise ValueError("TOP_K must be greater than 0.")

    if EMBEDDING_BATCH_SIZE <= 0:
        raise ValueError("EMBEDDING_BATCH_SIZE must be greater than 0.")

    if LLM_MAX_COMPLETION_TOKENS <= 0:
        raise ValueError("LLM_MAX_COMPLETION_TOKENS must be greater than 0.")
