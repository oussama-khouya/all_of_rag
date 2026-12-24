from typing import Any, Dict, List, Optional, Tuple  # BONUS 3: added Any, Dict, Optional
from pathlib import Path
import re
import os
from src.chunking import chunk, chunk_file, read_file
from tqdm import tqdm
import pickle


INDEXED_EXTENSIONS = {".py", ".txt", ".md"}
INDEX_DIR = "data/processed"
INDEX_FILE = "index.pkl"


# collect all files return a list of path string
def _collect_files(corpus_dir: str) -> List[str]:
    """Walk corpus_dir and return sorted paths of indexable files.

    Args:
        corpus_dir: Root directory to walk.

    Returns:
        Sorted list of file paths.
    """
    return sorted(
        str(p)
        for p in Path(corpus_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in INDEXED_EXTENSIONS
    )

# we tokenize the text return list of tokens
# ["hello", "user_name" ,"user", "name", "123"] for each chunk


def tokenize(text: str) -> List[str]:
    """Tokenize text for BM25 search.

    Lowercases, extracts words, and splits snake_case identifiers.

    Args:
        text: Text to tokenize.

    Returns:
        List of tokens.
    """
    # Lowercase first so words like "OpenAI" / "vLLM" stay whole
    raw_tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())

    tokens: List[str] = []
    for token in raw_tokens:
        tokens.append(token)

        # Split snake_case: "my_function" -> ["my", "function"]
        if "_" in token:
            parts = [p for p in token.split("_") if p]
            if len(parts) > 1:
                tokens.extend(parts)

    return tokens


# tuple( list(chunks), [ [tokens of each chunk],[]])
# BONUS 3: build or incrementally update the index (reuses unchanged files)
def build_index(
    corpus_dir: str,
    max_chunk_size: int,
    existing: Optional[Dict[str, Any]] = None,
) -> Tuple[List[chunk], List[List[str]], Dict[str, int], bool]:
    """Build or incrementally update the search index (BONUS 3).

    Args:
        corpus_dir: Path to the corpus (e.g. "data/raw").
        max_chunk_size: Maximum chunk size in characters.
        existing: Previously saved index dict to reuse unchanged files.

    Returns:
        Tuple of (chunks, tokenized_corpus, file_mtimes, did_change).
    """
    files = _collect_files(corpus_dir)
    print(f"Found {len(files)} files to index.")

    # BONUS 3: Only reuse old chunks if max_chunk_size stayed the same
    can_reuse = (
        existing is not None
        and existing.get("max_chunk_size") == max_chunk_size
        and "file_mtimes" in existing
    )

    # BONUS 3: Load old timestamps and group old chunks by file path
    old_mtimes: Dict[str, int] = {}
    old_by_file: Dict[str, List[Tuple[chunk, List[str]]]] = {}
    if can_reuse and existing is not None:
        old_mtimes = existing["file_mtimes"]
        for c, tokens in zip(existing["chunks"], existing["tokenized"]):
            old_by_file.setdefault(c[0], []).append((c, tokens))

    all_chunks: List[chunk] = []
    tokenized: List[List[str]] = []
    new_mtimes: Dict[str, int] = {}
    reused = 0
    updated = 0

    # BONUS 3: Keep unchanged files; re-chunk and re-tokenize only changed/new ones
    for file_path in tqdm(files, desc="Indexing files"):
        mtime = os.stat(file_path).st_mtime_ns
        new_mtimes[file_path] = mtime

        if can_reuse and old_mtimes.get(file_path) == mtime:
            reused += 1
            for c, tokens in old_by_file.get(file_path, []):
                all_chunks.append(c)
                tokenized.append(tokens)
        else:
            updated += 1
            text_file = read_file(file_path)
            if not text_file.strip():
                continue
            path_text = " ".join(Path(file_path).parts)
            for c in chunk_file(file_path, text_file, max_chunk_size):
                all_chunks.append(c)
                tokenized.append(tokenize(c[3]) + tokenize(path_text))

    removed_files = set(old_mtimes) - set(new_mtimes)
    removed = len(removed_files)
    did_change = (not can_reuse) or (updated > 0) or (removed > 0)

    if can_reuse:
        print(f"Incremental: {reused} unchanged, {updated} updated, {removed} removed.")
    print(f"Created {len(all_chunks)} chunks.")
    return all_chunks, tokenized, new_mtimes, did_change


# create the dir and save the chunks and tokenized into pickle
def save_index(
    chunks: List[chunk],
    tokenized: List[List[str]],
    file_mtimes: Optional[Dict[str, int]] = None,  # BONUS 3: save per-file mtimes
    max_chunk_size: int = 2000,  # BONUS 3: save chunk size used
    index_dir: str = INDEX_DIR,
) -> None:
    """Save the index to disk as a pickle file.

    Args:
        chunks: List of Chunk tuples.
        tokenized: Tokenized corpus for BM25.
        file_mtimes: Dict mapping file_path to st_mtime_ns (BONUS 3).
        max_chunk_size: Chunk size used when building this index (BONUS 3).
        index_dir: Directory to save the index in.
    """
    os.makedirs(index_dir, exist_ok=True)
    path = os.path.join(index_dir, INDEX_FILE)
    with open(path, "wb") as f:
        pickle.dump(
            {
                "chunks": chunks,
                "tokenized": tokenized,
                "file_mtimes": file_mtimes or {},  # BONUS 3
                "max_chunk_size": max_chunk_size,  # BONUS 3
            },
            f,
        )
    print(f"Index saved to {path}")


# BONUS 3: Helper to load the full saved dict (including file_mtimes)
def _load_index_data(index_dir: str = INDEX_DIR) -> Dict[str, Any]:
    """Load the raw index dictionary from disk."""
    path = os.path.join(index_dir, INDEX_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Index not found at {path}. Run 'index' first."
        )
    with open(path, "rb") as f:
        data: Dict[str, Any] = pickle.load(f)
    return data


# this load the index into the disk from the pickle file
def load_index(
    index_dir: str = INDEX_DIR,
) -> Tuple[List[chunk], List[List[str]]]:
    """Load the index from disk.

    Args:
        index_dir: Directory containing the index file.

    Returns:
        Tuple of (chunks, tokenized_corpus).

    Raises:
        FileNotFoundError: If the index file does not exist.
    """
    data = _load_index_data(index_dir)
    return data["chunks"], data["tokenized"]


# call all other function b
# build the index  (chunks , tokenized) save it into pickle
def run_index(
    corpus_dir: str = "data/raw",
    max_chunk_size: int = 2000,
    semantic: bool = False,  # BONUS 1: pass True to also build embeddings.npy
) -> None:
    """Ingest corpus directory and save index under data/processed/.

    Args:
        corpus_dir: Directory containing raw files.
        max_chunk_size: Maximum chunk size in characters.
        semantic: If True, also build semantic embeddings on CPU (BONUS 1).
    """
    if not os.path.isdir(corpus_dir):
        print(f"Error: corpus directory '{corpus_dir}' not found.")
        return
    try:
        # BONUS 3: Load previous index if it exists so unchanged files are reused
        existing: Optional[Dict[str, Any]] = None
        if os.path.exists(os.path.join(INDEX_DIR, INDEX_FILE)):
            try:
                existing = _load_index_data(INDEX_DIR)
            except Exception:
                existing = None

        chunks, tokenized, mtimes, did_change = build_index(
            corpus_dir, max_chunk_size, existing
        )
        if did_change:
            save_index(chunks, tokenized, mtimes, max_chunk_size)

        # BONUS 1: Build semantic embeddings only when --semantic is passed
        from src.semantic import EMBEDDINGS_PATH, build_embeddings

        if semantic:
            build_embeddings(chunks, force=did_change)
        elif did_change and os.path.exists(EMBEDDINGS_PATH):
            os.remove(EMBEDDINGS_PATH)
            print("Removed outdated embeddings.npy (re-run with --semantic).")

        print("Ingestion complete! Indices saved under data/processed/")
    except Exception as e:
        print(f"Error during indexing: {e}")
