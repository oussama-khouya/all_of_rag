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

# BONUS 4: In-memory cache for the loaded model and embeddings.npy
_embed_model: Optional[object] = None
_cached_emb: Optional[np.ndarray] = None
_cached_emb_mtime: Optional[float] = None


def _load_embed_model() -> object:
    """Lazy-load the SentenceTransformer model on CPU (BONUS 1/4)."""
    global _embed_model
    if _embed_model is not None:
        return _embed_model

    # Import here so sentence-transformers only loads when semantic mode is used
    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model {EMBED_MODEL}...")
    _embed_model = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _embed_model


def load_embeddings() -> Optional[np.ndarray]:
    """Load embeddings.npy with an in-memory mtime cache (BONUS 4)."""
    global _cached_emb, _cached_emb_mtime
    if not os.path.exists(EMBEDDINGS_PATH):
        return None

    mtime = os.path.getmtime(EMBEDDINGS_PATH)
    if _cached_emb is not None and _cached_emb_mtime == mtime:
        return _cached_emb

    arr: np.ndarray = np.load(EMBEDDINGS_PATH)
    _cached_emb = arr
    _cached_emb_mtime = mtime
    return arr


def build_embeddings(chunks: List[chunk], force: bool = False) -> None:
    """Encode all chunks and save data/processed/embeddings.npy (BONUS 1).

    Args:
        chunks: All indexed chunks.
        force: Rebuild even if embeddings.npy already matches chunk count.
    """
    global _cached_emb, _cached_emb_mtime
    existing = load_embeddings()
    if not force and existing is not None and len(existing) == len(chunks):
        print("Semantic embeddings are already up to date.")
        return

    model = _load_embed_model()
    texts = [c[3] for c in chunks]

    # Built-in encoding handles batching, mean pooling, and normalization
    vecs: np.ndarray = np.asarray(
        model.encode(  # type: ignore[attr-defined]
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=True,
        ),
        dtype=np.float32,
    )

    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)
    np.save(EMBEDDINGS_PATH, vecs)
    _cached_emb = vecs
    _cached_emb_mtime = os.path.getmtime(EMBEDDINGS_PATH)
    print(f"Embeddings saved to {EMBEDDINGS_PATH}")


def semantic_scores(query: str, embeddings: np.ndarray) -> np.ndarray:
    """Score every chunk against the query using model.similarity() (BONUS 1)."""
    model = _load_embed_model()
    query_vec = model.encode(  # type: ignore[attr-defined]
        query, normalize_embeddings=True
    )
    similarities = model.similarity(query_vec, embeddings)[0]  # type: ignore[attr-defined]
    scores: np.ndarray = np.asarray(similarities, dtype=np.float32)
    return scores
