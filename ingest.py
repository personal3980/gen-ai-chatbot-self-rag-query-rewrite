"""Run: python ingest.py. Child vectors carry parent text and page metadata."""
import hashlib

from pypdf import PdfReader

from config import PDF_DIR, Services

PARENT_SIZE = 2400
CHILD_SIZE = 600


def chunks(text, size, overlap):
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Require size > overlap >= 0.")
    for start in range(0, len(text), size - overlap):
        piece = text[start:start + size].strip()
        if piece:
            yield start, piece
        if start + size >= len(text):
            break


def document_records(path):
    document_id = hashlib.sha256(path.read_bytes()).hexdigest()[:20]
    records = []
    for page_number, page in enumerate(PdfReader(path).pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            raise ValueError(f"{path.name}, page {page_number}: no text. Apply OCR before ingestion.")
        for parent_start, parent in chunks(text, PARENT_SIZE, 300):
            parent_id = f"{document_id}-p{page_number}-{parent_start}"
            for child_start, child in chunks(parent, CHILD_SIZE, 100):
                records.append({"id": f"{parent_id}-c{child_start}", "metadata": {
                    "document_id": document_id, "source": path.name,
                    "page": page_number, "parent_id": parent_id,
                    "parent_text": parent, "child_text": child,
                    "parent_offset": parent_start, "child_offset": child_start,
                }})
    return records


def ingest():
    paths = sorted(PDF_DIR.glob("*.pdf"))
    if not paths:
        raise ValueError(f"Put PDFs in {PDF_DIR} first.")
    # Validate all PDFs before writing anything remotely.
    records = [record for path in paths for record in document_records(path)]
    if not records:
        raise ValueError("No PDF text found.")
    services = Services()
    # A content-addressed corpus isolates changed/removed files from previous runs.
    corpus_id = hashlib.sha256("".join(sorted(record["id"] for record in records)).encode()).hexdigest()
    for start in range(0, len(records), 64):
        batch = records[start:start + 64]
        vectors = services.embed([record["metadata"]["child_text"] for record in batch])
        for record, vector in zip(batch, vectors):
            record["values"] = vector
            record["metadata"].update(corpus_id=corpus_id,
                                      embedding_model=services.embedding_model)
            # Corpus prefix avoids modifying vectors used by another corpus.
            record["id"] = f"{corpus_id[:16]}-{record['id']}"
        services.upsert(batch)
    # The app computes the same corpus ID to select this document version.
    print(f"Stored {len(records)} child vectors from {len(paths)} PDFs in {services.namespace}.")
    print("Pinecone is eventually consistent; allow a short delay before searching.")


if __name__ == "__main__":
    ingest()
