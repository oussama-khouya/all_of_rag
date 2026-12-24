"""Search the BM25 index and return top-k results.

Loads the pre-built index once and uses BM25Okapi for ranking.
"""
import json
import os
from typing import List, Tuple

from rank_bm25 import BM25Okapi
from tqdm import tqdm

chunk = Tuple[str, int , int , str]

from src.indexing import load_index, tokenize
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)

def build_bm25(tokenized_corpus: List[List[str]]) -> BM25Okapi:
    """Build a BM25 index from a tokenized corpus.

    Args:
        tokenized_corpus: List of token lists, one per chunk.

    Returns:
        A BM25Okapi instance ready for querying.
    """
    return BM25Okapi(tokenized_corpus)

# Search the (tokenized_corpus) for the top-k most relevant chunks
# and return them as list of minimal recouces
# this search for one query (queston)
def search(
    query: str,
    chunks: List[chunk],
    bm25: BM25Okapi,
    k: int,
) -> List[MinimalSource]:
    """Search the index for the top-k most relevant chunks.

    Args:
        query: The search query.
        chunks: All indexed chunks.
        bm25: The BM25 index.
        k: Number of results to return.

    Returns:
        List of MinimalSource with file path and character range.
    """
    if k <= 0 or not query.strip():
        return []

    question_tokens = tokenize(query)
    if not question_tokens:
        return []

    # Get BM25 scores for all chunks bm25 is built with the tokenized corups 
    # the scores are list as list of chuckswe want the algho to reward the chunk that co 
    # scores[0] = chunk[0]
    scores = bm25.get_scores(question_tokens)

    if not any(s > 0 for s in scores):
        return []

    # Get top-k indices sorted by score (descending)
    top_indices = sorted(
        range(len(scores)), key=lambda i: scores[i], reverse=True
    )[:k]

    return [
        MinimalSource(
            file_path=chunks[i][0],
            first_character_index=chunks[i][1],
            last_character_index=chunks[i][2],
        )
        for i in top_indices
    ]

# Run search over a dataset of questions and write a StudentSearchResults file
def run_search_dataset(
    dataset_path: str,
    k: int = 10,
    save_directory: str = "data/output/search_results",
) -> None:
    """Run search over a dataset of questions and write a StudentSearchResults file.

    Args:
        dataset_path: Path to dataset JSON file.
        k: Number of results per question.
        save_directory: Directory to save search results.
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
    except Exception as e:
        print(f"Error loading index: {e}")
        return

    all_results = [
        MinimalSearchResults(
            question_id=q.question_id,
            question=q.question,
            retrieved_sources=search(q.question, chunks, bm25, k),
        )
        for q in tqdm(dataset.rag_questions, desc="Searching dataset")
    ]

    output = StudentSearchResults(search_results=all_results, k=k)
    os.makedirs(save_directory, exist_ok=True)
    out_file = os.path.join(save_directory, os.path.basename(dataset_path))
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(output.model_dump_json(indent=2))
    print(f"Saved student_search_results to {out_file}")

