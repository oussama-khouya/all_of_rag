"""BONUS 1: Semantic embeddings using a lightweight CPU model.

Uses sentence-transformers/all-MiniLM-L6-v2 via the already-installed
transformers + torch + numpy packages (no extra dependencies).
Vectors are L2-normalized so cosine similarity = simple dot product.
"""
import os
from typing import List, Optional, Tuple

import numpy as np
from tqdm import tqdm

from src.chunking import chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDINGS_PATH = "data/processed/embeddings.npy"
MAX_EMBED_LENGTH = 256  # keep CPU encoding fast

# BONUS 4: In-memory cache for the loaded model and embeddings.npy
_embed_tokenizer: Optional[object] = None
_embed_model: Optional[object] = None
_cached_emb: Optional[np.ndarray] = None
_cached_emb_mtime: Optional[float] = None


def _load_embed_model() -> Tuple[object, object]:
    """Lazy-load the MiniLM model and tokenizer on CPU."""
    global _embed_tokenizer, _embed_model
    if _embed_tokenizer is not None and _embed_model is not None:
        return _embed_tokenizer, _embed_model

    # Import here so torch/transformers only load when semantic mode is used
    from transformers import AutoModel, AutoTokenizer

    print(f"Loading embedding model {EMBED_MODEL}...")
    _embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
    model = AutoModel.from_pretrained(EMBED_MODEL)
    model.eval()
    _embed_model = model
    return _embed_tokenizer, _embed_model


def encode_texts(
    texts: List[str], batch_size: int = 32, show_progress: bool = False
) -> np.ndarray:
    """Turn a list of strings into L2-normalized embedding vectors.

    Args:
        texts: Strings to embed.
        batch_size: Number of texts encoded per step.
        show_progress: Show a tqdm bar when True.

    Returns:
        Float32 array of shape (len(texts), 384).
    """
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    import torch

    tokenizer, model = _load_embed_model()
    steps = range(0, len(texts), batch_size)
    if show_progress:
        steps = tqdm(steps, desc="Embedding chunks")  # type: ignore[assignment]

    batches: List[np.ndarray] = []
    with torch.no_grad():
        for i in steps:
            inputs = tokenizer(  # type: ignore[operator]
                texts[i:i + batch_size],
                padding=True,
                truncation=True,
                max_length=MAX_EMBED_LENGTH,
                return_tensors="pt",
            )
            outputs = model(**inputs)  # type: ignore[operator]

            # Mean pooling: average all real token vectors (ignore padding)
            attention_mask = inputs["attention_mask"].unsqueeze(-1).float()
            masked_vectors = outputs.last_hidden_state * attention_mask
            summed_vectors = masked_vectors.sum(dim=1)
            token_counts = attention_mask.sum(dim=1).clamp(min=1e-9)
            mean_vectors = summed_vectors / token_counts
            arr = mean_vectors.cpu().numpy().astype(np.float32)

            # L2 normalize each vector so dot product == cosine similarity
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            safe_norms = np.maximum(norms, 1e-9)
            normalized = arr / safe_norms
            batches.append(normalized)

    return np.vstack(batches)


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
    """Encode all chunks and save data/processed/embeddings.npy.

    Args:
        chunks: All indexed chunks.
        force: Rebuild even if embeddings.npy already matches chunk count.
    """
    global _cached_emb, _cached_emb_mtime
    existing = load_embeddings()
    if not force and existing is not None and len(existing) == len(chunks):
        print("Semantic embeddings are already up to date.")
        return

    os.makedirs(os.path.dirname(EMBEDDINGS_PATH), exist_ok=True)
    vecs = encode_texts([c[3] for c in chunks], show_progress=True)
    np.save(EMBEDDINGS_PATH, vecs)
    _cached_emb = vecs
    _cached_emb_mtime = os.path.getmtime(EMBEDDINGS_PATH)
    print(f"Embeddings saved to {EMBEDDINGS_PATH}")


def semantic_scores(query: str, embeddings: np.ndarray) -> np.ndarray:
    """Return cosine similarity between query and every chunk embedding."""
    query_vec = encode_texts([query], batch_size=1)[0]
    scores: np.ndarray = embeddings @ query_vec
    return scores
