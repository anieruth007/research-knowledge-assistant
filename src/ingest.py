"""Load PDFs/DOCX from data/, chunk them, embed, and persist a FAISS index.

Run:
    python src/ingest.py

Re-run any time files in data/ change — the index is rebuilt from scratch.
"""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf import PdfReader
from docx import Document as DocxDocument

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
INDEX_DIR = Path(__file__).resolve().parent.parent / "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# 800 chars (~150-200 tokens) keeps each chunk focused on one idea/paragraph
# from a research paper, so retrieval doesn't dilute a match with unrelated
# text. 120-char overlap (~15%) prevents a sentence that straddles a chunk
# boundary from losing context in both neighbouring chunks.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def read_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def load_documents() -> list[Document]:
    """Read every PDF/DOCX in data/ into one Document per file."""
    documents = []
    for path in sorted(DATA_DIR.iterdir()):
        if path.suffix.lower() == ".pdf":
            text = read_pdf(path)
        elif path.suffix.lower() == ".docx":
            text = read_docx(path)
        else:
            continue

        if not text.strip():
            print(f"  skipping {path.name}: no extractable text")
            continue

        documents.append(
            Document(page_content=text, metadata={"source_filename": path.name})
        )
        print(f"  loaded {path.name} ({len(text)} chars)")

    return documents


def chunk_documents(documents: list[Document]) -> list[Document]:
    """Split each document and tag every chunk with a stable chunk_id."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )

    chunks = []
    for doc in documents:
        doc_chunks = splitter.split_documents([doc])
        for i, chunk in enumerate(doc_chunks):
            chunk.metadata["chunk_id"] = f"{doc.metadata['source_filename']}::chunk_{i}"
        chunks.extend(doc_chunks)

    return chunks


def build_index(chunks: list[Document]) -> None:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(INDEX_DIR))


def write_manifest(documents: list[Document], chunks: list[Document]) -> None:
    """Persist corpus stats alongside the index for the dashboard to read,
    so it doesn't need to reach into FAISS/docstore internals."""
    chars_by_source = {
        doc.metadata["source_filename"]: len(doc.page_content) for doc in documents
    }
    chunks_by_source = Counter(chunk.metadata["source_filename"] for chunk in chunks)

    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "total_documents": len(documents),
        "total_chunks": len(chunks),
        "documents": [
            {
                "filename": filename,
                "characters": chars_by_source[filename],
                "chunks": chunks_by_source[filename],
            }
            for filename in sorted(chars_by_source)
        ],
    }
    (INDEX_DIR / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def main() -> None:
    if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
        raise SystemExit(f"No files found in {DATA_DIR}. Add PDFs/DOCX and re-run.")

    print(f"Loading documents from {DATA_DIR}...")
    documents = load_documents()
    if not documents:
        raise SystemExit("No PDF/DOCX files with extractable text were found.")

    print(f"\nChunking {len(documents)} document(s) "
          f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    chunks = chunk_documents(documents)
    print(f"  produced {len(chunks)} chunks")

    print(f"\nEmbedding with {EMBEDDING_MODEL} and building FAISS index...")
    build_index(chunks)
    write_manifest(documents, chunks)
    print(f"\nIndex saved to {INDEX_DIR}")


if __name__ == "__main__":
    main()
