"""Build a versioned ChromaDB index without destroying the active index on failure."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT_DIR / "data" / "interim" / "articles.json"
DB_DIR = ROOT_DIR / "data" / "processed" / "chroma_db"
ACTIVE_COLLECTION_FILE = DB_DIR / "active_collection.json"

COLLECTION_NAME = "egyptian_civil_code"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Chunk settings
CHUNK_SIZE = 900
CHUNK_OVERLAP = 120
BATCH_SIZE = 64


def load_articles(path: Path | None = None) -> list[dict[str, Any]]:
    """Load and validate the extracted article records before touching the DB."""
    path = path or INPUT_FILE
    if not path.exists():
        raise FileNotFoundError(f"Articles file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, dict):
        for key in ("articles", "data", "items"):
            if isinstance(data.get(key), list):
                data = data[key]
                break

    if not isinstance(data, list) or not data:
        raise ValueError("Expected a non-empty list of article objects in articles.json.")

    seen: set[str] = set()
    for index, article in enumerate(data):
        if not isinstance(article, dict):
            raise TypeError(
                f"Article record at index {index} is not an object."
            )
        number = get_article_number(article)
        if not number.isdigit():
            raise ValueError(
                f"Article record at index {index} has an invalid article number: {number!r}."
            )
        if number in seen:
            raise ValueError(
                f"Duplicate article number {number}; refusing to build an ambiguous index."
            )
        seen.add(number)
        if not get_article_text(article):
            raise ValueError(
                f"Article {number} has empty text; refusing to build an incomplete index."
            )

    return data


def get_article_text(article: dict[str, Any]) -> str:
    for key in ("text", "article_text", "content", "clean_text"):
        value = article.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def get_article_number(article: dict[str, Any]) -> str:
    for key in ("article_number", "number", "article_id", "id"):
        value = article.get(key)
        if value is not None:
            digits = str(value).translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
            return digits.strip()
    return "unknown"


def arabic_indic_digits(value: str) -> str:
    """Convert ASCII digits to Arabic-Indic digits for readable article headings."""
    return str(value).translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))


def canonicalize_article_heading(text: str, article_number: str) -> str:
    """Normalize a recognized first-line article label while preserving its body."""
    lines = text.splitlines()
    if not lines:
        return text
    # The source PDF extraction sometimes reverses multi-digit labels and places
    # parentheses around digits; some labels share a line with the article body.
    match = re.match(
        r"^\s*(?:مادة|المادة)\s*(?:[()]\s*)*([٠-٩0-9]{1,4})(?:\s*[()])?",
        lines[0],
    )
    if match:
        suffix = lines[0][match.end():]
        lines[0] = f"مادة {arabic_indic_digits(article_number)}{suffix}"
    return "\n".join(lines)


def split_text(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    """Split text with overlap and prefer sentence/word boundaries."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = max(
                text.rfind("۔", start, end),
                text.rfind(".", start, end),
                text.rfind("؛", start, end),
                text.rfind(" ", start, end),
            )
            if boundary > start + chunk_size // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _activate_collection(
    collection_name: str,
    indexed_chunks: int,
    article_count: int,
    source_hash: str,
) -> None:
    """Atomically switch retrieval to a fully built collection."""
    DB_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "collection_name": collection_name,
        "base_collection_name": COLLECTION_NAME,
        "embedding_model": MODEL_NAME,
        "indexed_chunks": indexed_chunks,
        "article_count": article_count,
        "source_file": str(INPUT_FILE.relative_to(ROOT_DIR)).replace("\\", "/"),
        "source_sha256": source_hash,
        "built_at_utc": datetime.now(UTC).isoformat(),
    }
    temporary = ACTIVE_COLLECTION_FILE.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(ACTIVE_COLLECTION_FILE)


def main() -> None:
    # Validate the entire source before creating/deleting/changing any collection.
    articles = load_articles()
    source_hash = _source_sha256(INPUT_FILE)
    print(f"Validated {len(articles)} unique non-empty articles.")
    print(f"Source SHA-256: {source_hash}")

    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Vector-store dependencies missing. Run: pip install -r requirements.txt"
        ) from exc

    DB_DIR.mkdir(parents=True, exist_ok=True)
    build_stamp = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    staging_name = f"{COLLECTION_NAME}_v{build_stamp}_{uuid.uuid4().hex[:6]}"
    if len(staging_name) > 63:
        staging_name = staging_name[:63]

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = None

    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    ids: list[str] = []
    skipped = 0

    for article_index, article in enumerate(articles):
        article_number = get_article_number(article)
        article_text = canonicalize_article_heading(
            get_article_text(article), article_number
        )
        chunks = split_text(article_text)
        if not chunks:
            skipped += 1
            continue
        for chunk_index, chunk in enumerate(chunks):
            chunk_id = f"article-{article_number}-chunk-{chunk_index}"
            metadata: dict[str, Any] = {
                "article_number": article_number,
                "chunk_index": chunk_index,
                "source_article_index": article_index,
            }
            for source_key in ("page_start", "page_end", "raw_number"):
                value = article.get(source_key)
                if isinstance(value, (str, int, float, bool)):
                    metadata[source_key] = value
            documents.append(chunk)
            metadatas.append(metadata)
            ids.append(chunk_id)

    if not documents:
        raise ValueError("No chunks were created; check article text fields.")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected; refusing to build the vector store.")

    try:
        collection = client.create_collection(
            name=staging_name,
            metadata={
                "description": "Versioned Egyptian Civil Code article chunks",
                "embedding_model": MODEL_NAME,
                "source_sha256": source_hash,
                "article_count": len(articles),
            },
        )
        print(f"Created {len(documents)} chunks; indexing in batches of {BATCH_SIZE}.")
        for start in range(0, len(documents), BATCH_SIZE):
            end = start + BATCH_SIZE
            batch_documents = documents[start:end]
            embeddings = model.encode(
                batch_documents,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()
            collection.add(
                ids=ids[start:end],
                documents=batch_documents,
                metadatas=metadatas[start:end],
                embeddings=embeddings,
            )
            print(f"Indexed {min(end, len(documents))}/{len(documents)} chunks")

        actual_count = collection.count()
        if actual_count != len(documents):
            raise RuntimeError(
                f"Index verification failed: expected {len(documents)} chunks, "
                f"found {actual_count}."
            )

        # This is the commit point. Until this atomic pointer switch, the old index remains active.
        _activate_collection(staging_name, actual_count, len(articles), source_hash)
    except Exception:
        # Remove only the failed staging build; never delete the currently active collection.
        # Cleanup is best-effort: preserve the original build exception if
        # ChromaDB also fails while listing or deleting the staging collection.
        with suppress(Exception):
            if any(
                (item if isinstance(item, str) else item.name) == staging_name
                for item in client.list_collections()
            ):
                client.delete_collection(staging_name)
        raise

    print("\n========== VECTOR STORE REPORT ==========")
    print(f"Input articles: {len(articles)}")
    print(f"Indexed chunks: {actual_count}")
    print(f"Skipped records: {skipped}")
    print(f"Database directory: {DB_DIR}")
    print(f"Active collection: {staging_name}")
    print(f"Active pointer: {ACTIVE_COLLECTION_FILE}")
    print("Vector store built and verified successfully.")
    print("Previous collection versions were preserved for rollback.")
    print("Data caveat: extracted legal text has not been fully verified against the source PDF.")


if __name__ == "__main__":
    main()
