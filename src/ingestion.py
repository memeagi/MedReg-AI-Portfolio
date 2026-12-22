from pathlib import Path
from pypdf import PdfReader
import re
import hashlib

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

# Document configuration
DOCUMENTS = {
    "EU_MDR.pdf": "EU MDR",
    "EU_AI_Act.pdf": "EU AI Act"
}

# Chunk configuration
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def clean_text(text):
    """Normalize whitespace in extracted PDF text."""
    return re.sub(r"\s+", " ", text).strip()


def extract_pdf(file_path, regulation):
    """Extract text and metadata from each PDF page."""

    reader = PdfReader(file_path)
    pages = []

    document_hash = hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()

    for page_number, page in enumerate(reader.pages, start=1):

        text = clean_text(page.extract_text() or "")

        if text:
            pages.append({
                "text": text,
                "source": file_path.name,
                "regulation": regulation,
                "page": page_number,
                "document_hash": document_hash
            })

    print(f"Document: {file_path.name}")
    print(f"Total PDF pages: {len(reader.pages)}")
    print(f"Pages extracted: {len(pages)}")

    return pages


def chunk_text(text):
    """Split text into overlapping passages."""

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start + CHUNK_OVERLAP:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(start + 1, end - CHUNK_OVERLAP)

    return chunks


def create_chunks(pages):
    """Create searchable chunks with source metadata."""

    all_chunks = []

    for page in pages:

        chunks = chunk_text(page["text"])

        for index, chunk in enumerate(chunks, start=1):

            chunk_id = (
                f'{page["document_hash"][:16]}_'
                f'p{page["page"]}_c{index}'
            )

            all_chunks.append({
                "id": chunk_id,
                "text": chunk,
                "source": page["source"],
                "regulation": page["regulation"],
                "page": page["page"],
                "chunk_number": index,
                "document_hash": page["document_hash"]
            })

    return all_chunks


def load_documents():
    """Load and process all configured regulations."""

    all_pages = []

    for filename, regulation in DOCUMENTS.items():

        file_path = DATA_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Required document not found: {file_path}"
            )

        pages = extract_pdf(file_path, regulation)
        all_pages.extend(pages)

        print("-" * 50)

    all_chunks = create_chunks(all_pages)

    if not all_chunks:
        raise ValueError("No document text was extracted.")

    return all_chunks


if __name__ == "__main__":

    print("=" * 50)
    print("MedReg AI - Document Ingestion")
    print("=" * 50)

    chunks = load_documents()

    print(f"Total chunks created: {len(chunks)}")

    print("\nSample chunk:")
    print("-" * 50)

    sample = chunks[0]

    print(f'ID: {sample["id"]}')
    print(f'Source: {sample["source"]}')
    print(f'Regulation: {sample["regulation"]}')
    print(f'PDF page: {sample["page"]}')
    print(f'Characters: {len(sample["text"])}')

    print("\nExtracted text:")
    print(sample["text"])

    print("\nDocument ingestion completed successfully.")
