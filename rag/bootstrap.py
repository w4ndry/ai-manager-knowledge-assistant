import logging
from pathlib import Path
from threading import Lock

from rag.chunking import chunk_documents
from rag.config import (
    AUTO_BOOTSTRAP_ENABLED,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    SAMPLE_DOCUMENTS_PATH,
)
from rag.embedding import embed_chunks
from rag.ingestion import extract_pdf_text
from rag.vector_store import (
    count_documents,
    store_embeddings,
)

logger = logging.getLogger(__name__)

_bootstrap_lock = Lock()


def bootstrap_database() -> int:
    """
    Initialize the vector database with sample documents
    when automatic bootstrap is enabled and the
    database is empty.
    """

    # Step 1: Check bootstrap configuration
    if not AUTO_BOOTSTRAP_ENABLED:
        logger.info("Automatic bootstrap is disabled.")
        return 0

    with _bootstrap_lock:
        # Step 2: Check existing database
        existing_count = count_documents()

        if existing_count > 0:
            logger.info(
                "Database already contains %s chunks. Bootstrap skipped.",
                existing_count,
            )

            return 0

        logger.info("Starting database bootstrap...")

        # Step 3: Locate sample documents
        sample_path = Path(SAMPLE_DOCUMENTS_PATH)

        if not sample_path.is_dir():
            raise FileNotFoundError("Sample documents directory not found.")

        pdf_files = sorted(sample_path.glob("*.pdf"))

        if not pdf_files:
            raise FileNotFoundError("No sample PDF documents found.")

        documents = []

        # Step 4: Extract text from sample PDFs
        for pdf_path in pdf_files:
            logger.info(
                "Processing sample document: %s",
                pdf_path.name,
            )

            with pdf_path.open("rb") as pdf_file:
                extracted_pages = extract_pdf_text(
                    pdf_file,
                    pdf_path.name,
                )

                documents.extend(extracted_pages)

        if not documents:
            raise RuntimeError("No text extracted from sample documents.")

        # Step 5: Text chunking
        chunks = chunk_documents(
            documents,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )

        if not chunks:
            raise RuntimeError("No chunks generated during bootstrap.")

        # Step 6: Generate embeddings
        embedded_chunks = embed_chunks(chunks)

        if len(embedded_chunks) != len(chunks):
            raise RuntimeError("Bootstrap embedding count mismatch.")

        # Step 7: Store embeddings
        stored_count = store_embeddings(embedded_chunks)

        if stored_count != len(embedded_chunks):
            raise RuntimeError("Failed to store all bootstrap embeddings.")

        logger.info(
            "Database bootstrap completed. Stored %s chunks.",
            stored_count,
        )

        return stored_count
