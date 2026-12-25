"""BONUS 1: Semantic embeddings using sentence-transformers on CPU.

Encodes all chunks once with all-MiniLM-L6-v2 and saves them to
data/processed/embeddings.npy. At search time, encodes the query and
scores every chunk using model.similarity().
"""
import os
from typing import List, Optional

import numpy as np

from src.chunking import chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDINGS_PATH = "data/processed/embeddings.npy"

# Lazy-loaded so BM25 commands don't wait for the model to load
_embed_model: Optional[object] = None


def _load_embed_model() -> object:
    """Load the SentenceTransformer model on CPU (BONUS 1)."""
    global _embed_model
    if _embed_model is None:
        from sentence_transformers import SentenceTransformer

        print(f"Loading embedding model {EMBED_MODEL}...")
        _embed_model = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _embed_model


def load_embeddings() -> Optional[np.ndarray]:
    """Load saved chunk embeddings from disk (BONUS 1)."""
    if not os.path.exists(EMBEDDINGS_PATH):
        return None
    arr: np.ndarray = np.load(EMBEDDINGS_PATH)
    return arr


def build_embeddings(chunks: List[chunk]) -> None:
    """Encode all chunks with encode_document() and save embeddings.npy (BONUS 1).

    Args:
        chunks: All indexed chunks.
    """
    model = _load_embed_model()
    texts = [c[3] for c in chunks]

    # Built-in encode_document handles batching, mean pooling, and normalization
    vecs: np.ndarray = np.asarray(
        model.encode_document(  # type: ignore[attr-defined]
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=True,
        ),
        dtype=np.float32,
    )

    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)
    np.save(EMBEDDINGS_PATH, vecs)
    print(f"Embeddings saved to {EMBEDDINGS_PATH}")


def semantic_scores(query: str, embeddings: np.ndarray) -> np.ndarray:
    """Encode query with encode_query() and score using similarity() (BONUS 1)."""
    model = _load_embed_model()
    query_vec = model.encode_query(  # type: ignore[attr-defined]
        query, normalize_embeddings=True
    )
    similarities = model.similarity(query_vec, embeddings)[0]  # type: ignore[attr-defined]
    scores: np.ndarray = np.asarray(similarities, dtype=np.float32)
    return scores
