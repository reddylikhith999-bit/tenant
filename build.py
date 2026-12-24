
from __future__ import annotations

import re
import uuid
import zipfile

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams
)

from sentence_transformers import SentenceTransformer


# =========================================
# 1. PROJECT PATHS
# =========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "Data"

SOURCE_DOC = DATA_DIR / "tenancy_ocr.md"

DB_DIR_PATH = DATA_DIR / "tenancy_qdrant.db"

DB_ZIP_PATH = DATA_DIR / "tenancy_qdrant.db.zip"


# =========================================
# 2. CONFIGURATION
# =========================================

COLLECTION_NAME = "tenancy_act"

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 1200

CHUNK_OVERLAP = 200

BATCH_SIZE = 64


# =========================================
# 3. LOAD AND SPLIT DOCUMENT
# =========================================

def load_sections(
    doc_path: Path
) -> list[dict[str, str]]:

    if not doc_path.exists():

        raise FileNotFoundError(
            f"Missing source document: {doc_path}"
        )

    raw_text = doc_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    if not raw_text.strip():

        raise ValueError(
            "Source document is empty."
        )

    # Split using Markdown headings

    parts = re.split(
        r"(?m)(?=^#{1,3}\s+)",
        raw_text.strip()
    )

    chunks = []

    for idx, part in enumerate(
        parts,
        start=1
    ):

        cleaned = part.strip()

        if not cleaned:
            continue

        first_line = cleaned.splitlines()[0]

        section_label = (
            first_line.lstrip("#").strip()[:120]
            or f"Section {idx}"
        )

        # Split large sections into overlapping chunks

        start = 0

        part_num = 1

        while start < len(cleaned):

            end = start + CHUNK_SIZE

            piece = cleaned[start:end].strip()

            if piece:

                chunks.append(
                    {
                        "section": (
                            section_label
                            if part_num == 1
                            else f"{section_label} (part {part_num})"
                        ),

                        "text": piece,

                        "source": str(
                            doc_path
                        )
                    }
                )

            if end >= len(cleaned):
                break

            start = end - CHUNK_OVERLAP

            part_num += 1

    return chunks


# =========================================
# 4. CREATE EMBEDDINGS
# =========================================

def generate_embeddings(
    chunks: list[dict[str, str]],
    embedder: SentenceTransformer
):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    print("Generating embeddings...")

    vectors = embedder.encode(
        texts,

        normalize_embeddings=True,

        show_progress_bar=True,

        batch_size=32
    )

    return vectors


# =========================================
# 5. BUILD QDRANT DATABASE
# =========================================

def build_index() -> None:

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load document

    print("\nLoading tenancy document...")

    chunks = load_sections(
        SOURCE_DOC
    )

    print(
        f"Total chunks generated: {len(chunks)}"
    )

    # Load embedding model

    print("\nLoading BGE embedding model...")

    embedder = SentenceTransformer(
        EMBEDDING_MODEL
    )

    # Generate vectors

    vectors = generate_embeddings(
        chunks,
        embedder
    )

    vector_size = vectors.shape[1]

    print(
        f"Embedding dimension: {vector_size}"
    )

    # Connect to Qdrant

    print("\nConnecting to Qdrant...")

    client = QdrantClient(
        path=str(DB_DIR_PATH)
    )

    try:

        # Delete existing collection

        if client.collection_exists(
            COLLECTION_NAME
        ):

            print(
                "Deleting existing collection..."
            )

            client.delete_collection(
                COLLECTION_NAME
            )

        # Create collection

        print(
            "Creating Qdrant collection..."
        )

        client.create_collection(

            collection_name=COLLECTION_NAME,

            vectors_config=VectorParams(

                size=vector_size,

                distance=Distance.COSINE

            )
        )

        # Prepare and upload batches

        print(
            "Uploading vectors to Qdrant..."
        )

        for start in range(
            0,
            len(chunks),
            BATCH_SIZE
        ):

            batch_chunks = chunks[
                start:start + BATCH_SIZE
            ]

            batch_vectors = vectors[
                start:start + BATCH_SIZE
            ]

            points = []

            for chunk, vector in zip(
                batch_chunks,
                batch_vectors
            ):

                # Stable UUID based on content

                unique_text = (
                    f"{chunk['section']}::"
                    f"{chunk['text']}"
                )

                point_id = str(
                    uuid.uuid5(
                        uuid.NAMESPACE_URL,
                        unique_text
                    )
                )

                payload: dict[str, Any] = {

                    "section": chunk["section"],

                    "text": chunk["text"],

                    "source": chunk["source"]

                }

                points.append(

                    PointStruct(

                        id=point_id,

                        vector=vector.tolist(),

                        payload=payload

                    )
                )

            client.upsert(

                collection_name=COLLECTION_NAME,

                points=points

            )

            print(
                f"Uploaded {min(start + BATCH_SIZE, len(chunks))}"
                f"/{len(chunks)} chunks"
            )

        # Verify collection

        info = client.get_collection(
            COLLECTION_NAME
        )

        print(
            f"\nIndexed points: {info.points_count}"
        )

    finally:

        client.close()

    # =====================================
    # 6. CREATE ZIP BACKUP
    # =====================================

    print("\nCreating Qdrant ZIP backup...")

    if DB_ZIP_PATH.exists():

        DB_ZIP_PATH.unlink()

    with zipfile.ZipFile(

        DB_ZIP_PATH,

        "w",

        compression=zipfile.ZIP_DEFLATED

    ) as zf:

        for file_path in DB_DIR_PATH.rglob("*"):

            if not file_path.is_file():
                continue

            if file_path.name in (
                ".lock",
                "LOCK"
            ):
                continue

            zf.write(

                file_path,

                arcname=file_path.relative_to(
                    DB_DIR_PATH
                )

            )

    print("\n================================")

    print("BUILD COMPLETED SUCCESSFULLY!")

    print("================================")

    print(
        f"Total chunks: {len(chunks)}"
    )

    print(
        f"Database: {DB_DIR_PATH}"
    )

    print(
        f"Backup: {DB_ZIP_PATH}"
    )


# =========================================
# 7. EXECUTION
# =========================================

if __name__ == "__main__":

    build_index()
