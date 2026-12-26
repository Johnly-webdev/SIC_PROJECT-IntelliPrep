import hashlib
import os
import re
from pathlib import Path

import chromadb
from google import genai
from pypdf import PdfReader

if __package__:
    from .subjects import SUBJECTS
else:
    from subjects import SUBJECTS

ROOT_DIR = Path(__file__).resolve().parents[1]
SUBJECTS_DIR = ROOT_DIR / "data" / "subjects"
CHROMA_DIR = ROOT_DIR / "data" / "chroma_db"
COLLECTION_NAME = "ipu_btech_cse_5th_sem"
EMBEDDING_MODEL = "gemini-embedding-001"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
MIN_TEXT_CHARS = 100
EMBEDDING_BATCH_SIZE = 32


def split_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("chunk_size must be positive and overlap must be between 0 and chunk_size")

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def _extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    return "\n".join(page.extract_text() or "" for page in reader.pages).strip()


def _year_from_filename(filename: str) -> str:
    match = re.search(r"20\d{2}", filename)
    return match.group(0) if match else "unknown"


def _embedding_client(api_key: str | None = None) -> genai.Client:
    key = api_key or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY or pass api_key to generate PDF embeddings.")
    return genai.Client(api_key=key)


def _embed_chunks(client: genai.Client, chunks: list[str]) -> list[list[float]]:
    vectors = []
    for batch_start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[batch_start : batch_start + EMBEDDING_BATCH_SIZE]
        response = client.models.embed_content(model=EMBEDDING_MODEL, contents=batch)
        if not response.embeddings or len(response.embeddings) != len(batch):
            raise RuntimeError("Gemini returned an unexpected number of PDF embeddings.")
        vectors.extend(embedding.values for embedding in response.embeddings)
    return vectors


def ingest_pdfs(api_key: str | None = None) -> int:
    pdfs = []
    for code in SUBJECTS:
        for doc_type in ("syllabus", "pyqs"):
            folder = SUBJECTS_DIR / code.lower() / doc_type
            pdfs.extend(
                path for path in folder.rglob("*")
                if path.is_file() and path.suffix.lower() == ".pdf"
            )
    pdfs.sort()

    if not pdfs:
        print(f"No PDFs found under {SUBJECTS_DIR}. Add PDFs to each subject's syllabus or pyqs folder.")
        return 0

    documents = []
    metadatas = []
    ids = []
    accepted_sources = set()

    for pdf_path in pdfs:
        text = _extract_pdf_text(pdf_path)
        if len(text) < MIN_TEXT_CHARS:
            print(
                f"WARNING: {pdf_path} yielded only {len(text)} text characters; "
                "it may be scanned/image-based and require OCR. Skipping."
            )
            continue

        path_parts = pdf_path.relative_to(SUBJECTS_DIR).parts
        subject_code = path_parts[0].upper()
        doc_type = path_parts[1]
        source_file = pdf_path.relative_to(ROOT_DIR).as_posix()
        year = _year_from_filename(pdf_path.name)

        for chunk_index, chunk in enumerate(split_text(text)):
            chunk_id = hashlib.sha256(f"{source_file}:{chunk_index}".encode("utf-8")).hexdigest()
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append(
                {
                    "subject": subject_code,
                    "doc_type": doc_type,
                    "year": year,
                    "source_file": source_file,
                }
            )
        accepted_sources.add(source_file)

    if not documents:
        print("No PDFs with extractable text were found; no embeddings were saved.")
        return 0

    embeddings = _embed_chunks(_embedding_client(api_key), documents)
    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_or_create_collection(
        name=COLLECTION_NAME
    )

    for source_file in accepted_sources:
        collection.delete(where={"source_file": source_file})
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    print(f"Stored {len(documents)} chunks from {len(accepted_sources)} PDFs in {CHROMA_DIR}.")
    return len(documents)


if __name__ == "__main__":
    ingest_pdfs()
