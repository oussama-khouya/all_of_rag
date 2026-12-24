"""CLI entry point for the RAG pipeline.

All commands are invoked as: uv run python -m src <command> [options]
Built with Python Fire.
"""
import sys

import fire

from src.answer_generation import generate_answer, run_answer_dataset
from src.evaluation import run_evaluate
from src.indexing import run_index
from src.retriever import run_search_dataset, search_with_cache  # BONUS 4: cached search

# we use a fire module from google that let us  build cli auto
# we just make a class and each method inside that calss
# can become a command line


class CLI:
    """RAG against the machine CLI commands."""

    # uv run python -m src index
    # uv run python -m src index --max_chunk_size=1000 override it
    # BONUS 1: pass --semantic to also build embeddings.npy
    # BONUS 3: incremental indexing runs automatically when re-running index
    def index(self, max_chunk_size: int = 2000, semantic: bool = False) -> None:
        """Ingest data/raw/ and build the index under data/processed/.

        Args:
            max_chunk_size: Maximum chunk size in characters.
            semantic: If True, also build semantic embeddings (BONUS 1).
        """
        run_index("data/raw", max_chunk_size, semantic=semantic)

    # BONUS 1/2/4: --mode supports "bm25" (default), "semantic", or "hybrid"
    def search(self, query: str, k: int = 10, mode: str = "bm25") -> None:
        """Return the top-k sources for a single query.

        Args:
            query: The search query string.
            k: Number of results to return.
            mode: Retrieval mode ("bm25", "semantic", or "hybrid").
        """
        try:
            # BONUS 4: Uses cached index and on-disk query cache
            results, cache_hit = search_with_cache(query, k, mode=mode)
            if cache_hit:
                print("(cache hit)")
            if not results:
                print("No results found.")
                return
            for s in results:
                print(
                    f"{s.file_path} "
                    f"[{s.first_character_index}:{s.last_character_index}]"
                )
        except Exception as e:
            print(f"Error during search: {e}")

    # uv run python -m src search_dataset data/questions.json --mode hybrid
    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results",
        mode: str = "bm25",  # BONUS 1/2
    ) -> None:
        """Run search over a whole dataset and write a StudentSearchResults JSON.

        Args:
            dataset_path: Path to dataset JSON file.
            k: Number of results per question.
            save_directory: Output directory for results.
            mode: Retrieval mode ("bm25", "semantic", or "hybrid").
        """
        run_search_dataset(dataset_path, k, save_directory, mode=mode)

    def answer(self, query: str, k: int = 10, mode: str = "bm25") -> None:
        """Answer a single query using retrieved context.

        Args:
            query: The question to answer.
            k: Number of sources to retrieve.
            mode: Retrieval mode ("bm25", "semantic", or "hybrid").
        """
        try:
            # BONUS 4: Reuse cached search results when available
            sources, _ = search_with_cache(query, k, mode=mode)
            print(generate_answer(query, sources))
        except Exception as e:
            print(f"Error during answer: {e}")

    def answer_dataset(
        self,
        student_search_results_path: str,
        save_directory: str = "data/output/search_results_and_answer",
    ) -> None:
        """Generate answers for a dataset, producing StudentSearchResultsAndAnswer.

        Args:
            student_search_results_path: Path to StudentSearchResults JSON.
            save_directory: Output directory for results.
        """
        run_answer_dataset(student_search_results_path, save_directory)

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str,
    ) -> None:
        """Report recall@k against a ground-truth dataset.

        Args:
            student_search_results_path: Path to StudentSearchResults JSON.
            dataset_path: Path to ground-truth dataset JSON.
        """
        run_evaluate(student_search_results_path, dataset_path)


def main() -> None:
    """Entry point for the CLI."""
    try:
        fire.Fire(CLI)
    except SystemExit:
        pass
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
