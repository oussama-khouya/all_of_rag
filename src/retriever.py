"""Search the index and return top-k results.

Supports:
- bm25: classic lexical BM25Okapi (default, mandatory)
- semantic: cosine similarity on embeddings.npy (BONUS 1)
- hybrid: Reciprocal Rank Fusion of BM25 + semantic (BONUS 2)
Also caches the loaded index in memory and query results on disk (BONUS 4).
"""
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.indexing import INDEX_DIR, INDEX_FILE, load_index, tokenize
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from src.semantic import EMBEDDINGS_PATH, load_embeddings, semantic_scores

chunk = Tuple[str, int, int, str]

# BONUS 2: RRF constant (standard value)
RRF_K = 60

# BONUS 4: On-disk query cache so repeated CLI commands are instant
QUERY_CACHE_PATH = os.path.join(INDEX_DIR, "query_cache.json")
QueryCache = Dict[str, List[Dict[str, object]]]

# BONUS 4: In-memory cache so we don't reload index.pkl repeatedly
_cached_chunks: Optional[List[chunk]] = None
_cached_bm25: Optional[BM25Okapi] = None
_cached_index_mtime: Optional[float] = None


def build_bm25(tokenized_corpus: List[List[str]]) -> BM25Okapi:
    """Build a BM25 index from a tokenized corpus.

    Args:
        tokenized_corpus: List of token lists, one per chunk.

    Returns:
        A BM25Okapi instance ready for querying.
    """
    return BM25Okapi(tokenized_corpus)


# BONUS 4: Load chunks + BM25 once; reload only if index.pkl changed on disk
def load_index_cached(index_dir: str = INDEX_DIR) -> Tuple[List[chunk], BM25Okapi]:
    """Load chunks and BM25 using an in-memory mtime cache."""
    global _cached_chunks, _cached_bm25, _cached_index_mtime
    mtime = os.path.getmtime(os.path.join(index_dir, INDEX_FILE))
    if _cached_chunks is not None and _cached_bm25 is not None and _cached_index_mtime == mtime:
        return _cached_chunks, _cached_bm25

    chunks, tokenized = load_index(index_dir)
    bm25 = build_bm25(tokenized)
    _cached_chunks = chunks
    _cached_bm25 = bm25
    _cached_index_mtime = mtime
    return chunks, bm25


# BONUS 4: Load saved query cache from disk (returns empty dict on error)
def _load_cache() -> QueryCache:
    """Load query cache JSON from disk."""
    if not os.path.exists(QUERY_CACHE_PATH):
        return {}
    try:
        with open(QUERY_CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


# BONUS 4: Save query cache JSON to disk
def _save_cache(cache: QueryCache) -> None:
    """Save query cache JSON to disk."""
    try:
        os.makedirs(INDEX_DIR, exist_ok=True)
        with open(QUERY_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    except Exception:
        pass


# BONUS 4: Include file mtimes in the key so re-indexing auto-invalidates cache
def _cache_key(query: str, k: int, mode: str) -> str:
    """Build a unique cache key for (mode, k, index_mtime, emb_mtime, query)."""
    idx_path = os.path.join(INDEX_DIR, INDEX_FILE)
    idx_mtime = os.path.getmtime(idx_path) if os.path.exists(idx_path) else 0.0

    emb_mtime = 0.0
    if mode != "bm25" and os.path.exists(EMBEDDINGS_PATH):
        emb_mtime = os.path.getmtime(EMBEDDINGS_PATH)

    clean_query = query.strip().lower()
    return f"{mode}|{k}|{idx_mtime}|{emb_mtime}|{clean_query}"


def _to_sources(chunks: List[chunk], indices: List[int]) -> List[MinimalSource]:
    """Convert chunk indices to MinimalSource objects."""
    return [
        MinimalSource(
            file_path=chunks[i][0],
            first_character_index=chunks[i][1],
            last_character_index=chunks[i][2],
        )
        for i in indices
    ]


# BONUS 2: Fuse BM25 and semantic rankings with Reciprocal Rank Fusion
def _rrf_combine(bm25_scores: np.ndarray, sem_scores: np.ndarray, k: int) -> List[int]:
    """Combine two rankings using RRF: score = 1/(60+rank_bm25) + 1/(60+rank_sem)."""
    # Look at the top candidates from each ranking instead of all chunks
    pool = min(len(bm25_scores), max(k * 5, 50))
    bm25_order = np.argsort(bm25_scores)[::-1][:pool]
    sem_order = np.argsort(sem_scores)[::-1][:pool]

    rrf_scores: Dict[int, float] = {}

    for rank, idx in enumerate(bm25_order):
        if bm25_scores[idx] > 0:
            chunk_idx = int(idx)
            rrf_scores[chunk_idx] = rrf_scores.get(chunk_idx, 0.0) + 1.0 / (RRF_K + rank)

    for rank, idx in enumerate(sem_order):
        chunk_idx = int(idx)
        rrf_scores[chunk_idx] = rrf_scores.get(chunk_idx, 0.0) + 1.0 / (RRF_K + rank)

    ranked_indices = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)
    return ranked_indices[:k]


# Search the index for the top-k most relevant chunks
# Supports "bm25" (mandatory default), "semantic" (BONUS 1), and "hybrid" (BONUS 2)
def search(
    query: str,
    chunks: List[chunk],
    bm25: BM25Okapi,
    k: int,
    mode: str = "bm25",  # BONUS 1/2
    embeddings: Optional[np.ndarray] = None,  # BONUS 1/2
    cache: Optional[QueryCache] = None,  # BONUS 4
) -> List[MinimalSource]:
    """Search the index for the top-k most relevant chunks.

    Args:
        query: The search query.
        chunks: All indexed chunks.
        bm25: The BM25 index.
        k: Number of results to return.
        mode: "bm25" (default), "semantic" (BONUS 1), or "hybrid" (BONUS 2).
        embeddings: Pre-loaded embeddings array (optional).
        cache: Optional query cache dict (BONUS 4).

    Returns:
        List of MinimalSource with file path and character range.
    """
    if k <= 0 or not query.strip():
        return []
    if mode not in {"bm25", "semantic", "hybrid"}:
        raise ValueError(f"Unknown mode '{mode}'. Use 'bm25', 'semantic', or 'hybrid'.")

    # BONUS 4: Return cached results if we already ran this exact search
    key = ""
    if cache is not None:
        key = _cache_key(query, k, mode)
        if key in cache:
            return [MinimalSource.model_validate(s) for s in cache[key]]

    results: List[MinimalSource] = []
    if mode == "bm25":
        question_tokens = tokenize(query)
        if question_tokens:
            # scores[i] corresponds to chunks[i]
            scores = bm25.get_scores(question_tokens)
            if any(s > 0 for s in scores):
                # Pick the k chunks with the highest BM25 scores
                top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
                results = _to_sources(chunks, top_indices)
    else:
        # BONUS 1 & 2: Semantic or Hybrid search needs embeddings.npy
        emb = embeddings if embeddings is not None else load_embeddings()
        if emb is None or len(emb) != len(chunks):
            raise FileNotFoundError(
                "Semantic embeddings missing or outdated. "
                "Run 'uv run python -m src index --semantic' first."
            )

        sem = semantic_scores(query, emb)
        if mode == "semantic":
            top_sem = np.argsort(sem)[::-1][:k]
            top_indices = [int(i) for i in top_sem]
        else:
            # BONUS 2: Hybrid combines BM25 + semantic rankings using RRF
            question_tokens = tokenize(query)
            if question_tokens:
                bm = np.asarray(bm25.get_scores(question_tokens), dtype=np.float32)
            else:
                bm = np.zeros(len(chunks), dtype=np.float32)
            top_indices = _rrf_combine(bm, sem, k)
        results = _to_sources(chunks, top_indices)

    if cache is not None:
        cache[key] = [s.model_dump() for s in results]
    return results


# BONUS 4: Single-query CLI helper that uses the on-disk query cache
def search_with_cache(
    query: str, k: int = 10, mode: str = "bm25"
) -> Tuple[List[MinimalSource], bool]:
    """Run a single query with caching; returns (results, was_cache_hit)."""
    if k <= 0 or not query.strip():
        return [], False

    cache = _load_cache()
    key = _cache_key(query, k, mode)
    if key in cache:
        cached_results = [MinimalSource.model_validate(s) for s in cache[key]]
        return cached_results, True

    chunks, bm25 = load_index_cached()
    results = search(query, chunks, bm25, k, mode=mode, cache=cache)
    _save_cache(cache)
    return results, False


# Run search over a dataset of questions and write a StudentSearchResults file
def run_search_dataset(
    dataset_path: str,
    k: int = 10,
    save_directory: str = "data/output/search_results",
    mode: str = "bm25",  # BONUS 1/2
) -> None:
    """Run search over a dataset of questions and write a StudentSearchResults file.

    Args:
        dataset_path: Path to dataset JSON file.
        k: Number of results per question.
        save_directory: Directory to save search results.
        mode: "bm25" (default), "semantic" (BONUS 1), or "hybrid" (BONUS 2).
    """
    if not os.path.exists(dataset_path):
        print(f"Error: dataset not found at '{dataset_path}'")
        return

    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset = RagDataset.model_validate(json.load(f))
    except Exception as e:
        print(f"Error reading dataset: {e}")
        return

    try:
        # BONUS 4: Load index once (cached in memory)
        chunks, bm25 = load_index_cached()
        embeddings: Optional[np.ndarray] = None
        if mode != "bm25":
            embeddings = load_embeddings()
            if embeddings is None or len(embeddings) != len(chunks):
                print(
                    "Error: semantic embeddings missing or outdated. "
                    "Run 'uv run python -m src index --semantic' first."
                )
                return
    except Exception as e:
        print(f"Error loading index: {e}")
        return

    # BONUS 4: Load query cache once before loop, save once after loop
    cache = _load_cache()
    all_results = [
        MinimalSearchResults(
            question_id=q.question_id,
            question=q.question,
            retrieved_sources=search(
                q.question, chunks, bm25, k, mode=mode, embeddings=embeddings, cache=cache
            ),
        )
        for q in tqdm(dataset.rag_questions, desc="Searching dataset")
    ]
    _save_cache(cache)

    output = StudentSearchResults(search_results=all_results, k=k)
    os.makedirs(save_directory, exist_ok=True)
    out_file = os.path.join(save_directory, os.path.basename(dataset_path))
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(output.model_dump_json(indent=2))
    print(f"Saved student_search_results to {out_file}")
