from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader

MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

ALLOWED_MIME_TYPES = {
    "application/pdf",
    "application/octet-stream",
}


class PDFValidationError(ValueError):
    pass


def validate_pdf(
    pdf_file: BinaryIO,
    file_name: str,
) -> None:

    # 1. Validate file extension
    if Path(file_name).suffix.lower() != ".pdf":
        raise PDFValidationError("Only PDF files are allowed.")

    # 2. Validate file size
    pdf_file.seek(0, 2)
    file_size = pdf_file.tell()
    pdf_file.seek(0)

    if file_size == 0:
        raise PDFValidationError("The uploaded file is empty.")

    if file_size > MAX_FILE_SIZE_BYTES:
        raise PDFValidationError(f"File size exceeds {MAX_FILE_SIZE_MB} MB.")

    # 3. Validate reported MIME type
    mime_type = getattr(pdf_file, "type", None)

    if mime_type and mime_type not in ALLOWED_MIME_TYPES:
        raise PDFValidationError("Invalid file MIME type.")

    # 4. Validate PDF file signature
    header = pdf_file.read(5)
    pdf_file.seek(0)

    if header != b"%PDF-":
        raise PDFValidationError("The uploaded file is not a valid PDF.")


def extract_pdf_text(
    pdf_file: BinaryIO,
    file_name: str,
) -> list[dict]:

    # Validate before parsing
    validate_pdf(pdf_file, file_name)

    # 5. Validate PDF structure
    reader = PdfReader(pdf_file, strict=True)

    # 6. Validate password protection
    if reader.is_encrypted:
        raise PDFValidationError("Password-protected PDFs are not supported.")

    documents = []

    for page_number, page in enumerate(
        reader.pages,
        start=1,
    ):
        text = (page.extract_text() or "").strip()

        if not text:
            continue

        documents.append(
            {
                "text": text,
                "metadata": {
                    "source": file_name,
                    "page": page_number,
                },
            }
        )

    # 7. Validate extractable text
    if not documents:
        raise PDFValidationError(
            "No extractable text found in the PDF. The PDF may be blank or image-based."
        )

    return documents
