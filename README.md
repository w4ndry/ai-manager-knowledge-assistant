
# AI Manager Knowledge Assistant

A Retrieval-Augmented Generation (RAG) application
that enables employees to ask questions based on
internal company documents.

## Features

- Multiple PDF document uploads
- Frontend and backend PDF validation
- PDF text extraction
- Fixed-size sliding window chunking
- Batch embedding generation
- Persistent local vector storage
- Semantic similarity search
- Context-aware answer generation
- Source citations with document and page references
- Abstention for unsupported questions
- Automatic sample knowledge base initialization
- RAG evaluation and testing

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyPDF |
| Tokenization | Tiktoken |
| Embedding | text-embedding-3-small |
| Vector Database | ChromaDB |
| LLM Integration | OpenAI-compatible API |
| Environment Management | python-dotenv |
| Deployment | Streamlit Community Cloud |

## RAG Architecture

```mermaid
flowchart TD
    A[PDF Upload] --> B[PDF Validation]
    B --> C[Text Extraction]
    C --> D[Text Chunking]
    D --> E[Embedding Generation]
    E --> F[(ChromaDB)]

    G[User Question] --> H[Query Embedding]
    H --> I[Similarity Search]
    F --> I
    I --> J[Context Construction]
    J --> K[Prompt Construction]
    K --> L[LLM Answer Generation]
    L --> M[Source Citation]
    M --> N[Answer]
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/w4ndry/ai-manager-knowledge-assistant.git
cd ai-manager-knowledge-assistant
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

Configure your API key and model settings in `.env`.

Never commit API keys to the repository.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

## Sample Documents

The application includes three fictional documents:

- Company Standard Operating Procedure
- Employee Leave Policy
- Employee Handbook

To initialize the sample knowledge base
automatically, configure:

```ini
AUTO_BOOTSTRAP_ENABLED=true
```

## Deployment

Target platform: Streamlit Community Cloud.

Deployment configuration:

- Branch: main
- Entrypoint: app.py
- Secrets: Streamlit Secrets Management

## Current Limitations

- Prototype intended for demonstration purposes
- PDF-only document ingestion
- Maximum upload size of 10 MB per file
- No OCR support for scanned PDFs
- Shared vector database collection
- No user authentication or role-based access control
- Cloud local storage is not guaranteed to persist
- Uploaded user documents are not automatically backed up

Only fictional or non-confidential documents
should be used in the demo environment.

## Project Status

RAG Prototype - Deployment Preparation
