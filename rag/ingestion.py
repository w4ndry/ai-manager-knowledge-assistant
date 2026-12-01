from typing import BinaryIO

from pypdf import PdfReader


def extract_pdf_text(pdf_file: BinaryIO, file_name: str) -> list[dict]:
    pdf_file.seek(0)
    reader = PdfReader(pdf_file)

    if reader.is_encrypted:
        raise ValueError("Password-protected PDFs are not supported.")

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()

        if not text:
            continue

        documents.append(
            {"text": text, "metadata": {"source": file_name, "page": page_number}}
        )

    return documents
