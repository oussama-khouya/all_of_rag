"""Search the index and return top-k results.

Supports:
- bm25: classic lexical BM25Okapi (default, mandatory)
- semantic: cosine similarity on embeddings.npy (BONUS 1)
- hybrid: Reciprocal Rank Fusion of BM25 + semantic (BONUS 2)
"""
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.indexing import load_index, tokenize
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from src.semantic import load_embeddings, semantic_scores

chunk = Tuple[str, int, int, str]

# BONUS 2: RRF constant (standard value)
RRF_K = 60


def build_bm25(tokenized_corpus: List[List[str]]) -> BM25Okapi:
    """Build a BM25 index from a tokenized corpus.

    Args:
        tokenized_corpus: List of token lists, one per chunk.

    Returns:
        A BM25Okapi instance ready for querying.
    """
    return BM25Okapi(tokenized_corpus)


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
) -> List[MinimalSource]:
    """Search the index for the top-k most relevant chunks.

    Args:
        query: The search query.
        chunks: All indexed chunks.
        bm25: The BM25 index.
        k: Number of results to return.
        mode: "bm25" (default), "semantic" (BONUS 1), or "hybrid" (BONUS 2).
        embeddings: Pre-loaded embeddings array (optional).

    Returns:
        List of MinimalSource with file path and character range.
    """
    if k <= 0 or not query.strip():
        return []
    if mode not in {"bm25", "semantic", "hybrid"}:
        raise ValueError(f"Unknown mode '{mode}'. Use 'bm25', 'semantic', or 'hybrid'.")

    if mode == "bm25":
        question_tokens = tokenize(query)
        if not question_tokens:
            return []
        scores = bm25.get_scores(question_tokens)
        if not any(s > 0 for s in scores):
            return []
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return _to_sources(chunks, top_indices)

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
        return _to_sources(chunks, [int(i) for i in top_sem])

    # BONUS 2: Hybrid combines BM25 + semantic rankings using RRF
    question_tokens = tokenize(query)
    if question_tokens:
        bm = np.asarray(bm25.get_scores(question_tokens), dtype=np.float32)
    else:
        bm = np.zeros(len(chunks), dtype=np.float32)
    return _to_sources(chunks, _rrf_combine(bm, sem, k))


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
        chunks, tokenized = load_index()
        bm25 = build_bm25(tokenized)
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

    all_results = [
        MinimalSearchResults(
            question_id=q.question_id,
            question=q.question,
            retrieved_sources=search(
                q.question, chunks, bm25, k, mode=mode, embeddings=embeddings
            ),
        )
        for q in tqdm(dataset.rag_questions, desc="Searching dataset")
    ]

    output = StudentSearchResults(search_results=all_results, k=k)
    os.makedirs(save_directory, exist_ok=True)
    out_file = os.path.join(save_directory, os.path.basename(dataset_path))
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(output.model_dump_json(indent=2))
    print(f"Saved student_search_results to {out_file}")
