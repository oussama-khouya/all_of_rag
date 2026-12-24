"""Evaluate retrieval quality with recall@k.

Compares student search results against ground-truth answered
questions. A source counts as found if a retrieved chunk is in
the same file and the character ranges overlap with IoU >= 0.05.
"""
import json
import os
from typing import List

from src.models import (
    AnsweredQuestion,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)





# we how much that intersection represent from all there union percentage 
# the intersection between the truth and our result thats the iou
def _iou(
    start1: int, end1: int, start2: int, end2: int
) -> float:
    """Compute Intersection over Union of two character ranges.

    Both ranges are exclusive-end (Python slice style).

    Args:
        start1: Start of range 1.
        end1: End of range 1 (exclusive).
        start2: Start of range 2.
        end2: End of range 2 (exclusive).

    Returns:
        IoU value between 0.0 and 1.0.
    """
    inter_start = max(start1, start2)
    inter_end = min(end1, end2)
    intersection = max(0, inter_end - inter_start)

    union = (end1 - start1) + (end2 - start2) - intersection
    if union <= 0:
        return 0.0
    return intersection / union

# check if we  found the truth source in retrieved files yes or no 
# first by path 
# or by charcter inter more than  0.05
def _source_is_found(
    truth: MinimalSource,
    retrieved: List[MinimalSource],
) -> bool:
    """Check if a ground-truth source is found in retrieved results.

    A match requires same file path and IoU >= 0.05.

    Args:
        truth: The ground-truth source.
        retrieved: List of retrieved sources.

    Returns:
        True if the source was found.
    """
    return any(
        r.file_path == truth.file_path
        and _iou(
            truth.first_character_index,
            truth.last_character_index,
            r.first_character_index,
            r.last_character_index,
        ) >= 0.05
        for r in retrieved
    )

# calcuate how many soucre truth *(MinimalSource) exist in our List[MinimalSource] for one quesstion 
# and devided it by the len of our results 
def recall_at_k(
    truth_sources: List[MinimalSource],
    retrieved: List[MinimalSource],
    k: int,
) -> float:
    """Compute recall@k for one question.

    Recall@k = fraction of truth sources found in the top-k retrieved.

    Args:
        truth_sources: Ground-truth sources for this question.
        retrieved: Retrieved sources (already limited to top-k).
        k: The k value (used only to limit retrieved list).

    Returns:
        Recall value between 0.0 and 1.0.
    """
    if not truth_sources:
        return 1.0  # no sources to find = perfect recall

    top_k = retrieved[:k]
    found = sum(
        1 for s in truth_sources if _source_is_found(s, top_k)
    )
    return found / len(truth_sources)


def run_evaluate(
    student_search_results_path: str,
    dataset_path: str,
) -> None:
    """Evaluate recall@k of search results against ground truth.

    Args:
        student_search_results_path: Path to StudentSearchResults JSON.
        dataset_path: Path to AnsweredQuestions dataset JSON.
    """
    if not os.path.exists(student_search_results_path):
        print(f"Error: file not found '{student_search_results_path}'")
        return
    if not os.path.exists(dataset_path):
        print(f"Error: dataset not found at '{dataset_path}'")
        return

    try:
        with open(student_search_results_path, "r", encoding="utf-8") as f:
            student = StudentSearchResults.model_validate(json.load(f))
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset = RagDataset.model_validate(json.load(f))
    except Exception as e:
        print(f"Error reading evaluation data: {e}")
        return

    #truth_map = {
    #"q1": [source_A, source_B],
    #"q3": [source_C]
    # for anunswered question its skipped


    truth_map: dict[str, List[MinimalSource]] = {
        q.question_id: q.sources
        for q in dataset.rag_questions
        if isinstance(q, AnsweredQuestion)
    }

    for k in [1, 3, 5, 10]:
        recalls: List[float] = [
            recall_at_k(truth_map[sr.question_id], sr.retrieved_sources, k)
            for sr in student.search_results
            if sr.question_id in truth_map
        ]
        if recalls:
            avg = sum(recalls) / len(recalls)
            print(f"Recall@{k}: {avg:.3f}", end="  ")
        else:
            print(f"Recall@{k}: N/A", end="  ")
    print()