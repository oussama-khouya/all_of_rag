*This project has been created as part of the 42 curriculum by okhouya.*

# RAG Against the Machine

A lightweight, performant, and fully grounded Retrieval-Augmented Generation (RAG) system built from scratch in Python to answer complex technical questions about a large codebase (vLLM).

---

## Table of Contents
- [Description](#description)
- [System Architecture](#system-architecture)
- [Chunking Strategy](#chunking-strategy)
- [Retrieval Method](#retrieval-method)
- [Performance Analysis](#performance-analysis)
- [Design Decisions & Trade-offs](#design-decisions--trade-offs)
- [Challenges Faced](#challenges-faced)
- [Instructions & Setup](#instructions--setup)
- [Example Usage](#example-usage)
- [Resources & AI Usage](#resources--ai-usage)

---

## Description

Large Language Models (LLMs) have static knowledge cutoff dates and frequently hallucinate when queried about proprietary codebases, recent library updates, or specialized internal APIs. Instead of attempting costly fine-tuning or retraining, **Retrieval-Augmented Generation (RAG)** supplies the model with authoritative, real-time context fetched dynamically at inference time.

In this project, the system indexes the entire `vLLM` repository (~2,000 files, tens of thousands of lines of code and documentation). Given an arbitrary technical question, the system retrieves the top-$k$ most relevant text segments and prompts a local, lightweight model (`Qwen/Qwen3-0.6B`) to synthesize an answer strictly grounded in the retrieved sources.

---

## System Architecture

The pipeline consists of four decoupled, modular stages:

```
+-----------------------------------------------------------------------------+
|                                1. INGESTION                                 |
|                                                                             |
|   Corpus (data/raw/vllm-0.10.1)                                             |
|          │                                                                  |
|          ▼                                                                  |
|   Chunking Engine (chunking.py)                                             |
|     ├── Python: AST-boundary regex (def/class/@)                            |
|     └── Markdown/Text: Heading & paragraph splitting                        |
|          │                                                                  |
|          ▼                                                                  |
|   Tokenizer & Index Builder (indexing.py)                                    |
|     ├── Sub-word decomposition (camelCase & snake_case)                     |
|     └── Path-token enrichment (filename & directory tokens)                 |
|          │                                                                  |
|          ▼                                                                  |
|   Serialized BM25 Index (data/processed/index.pkl)                          |
+-----------------------------------------------------------------------------+
                                      │
                                      ▼
+-----------------------------------------------------------------------------+
|                                2. RETRIEVAL                                 |
|                                                                             |
|   Query ("How to configure OpenAI server?")                                 |
|          │                                                                  |
|          ▼                                                                  |
|   BM25Okapi Ranker (retriever.py)                                           |
|     ├── Scored over inverted index                                          |
|     └── Top-k MinimalSource locations (file_path, start_idx, end_idx)       |
+-----------------------------------------------------------------------------+
                                      │
                                      ▼
+-----------------------------------------------------------------------------+
|                          3. AUGMENTATION & ANSWER                           |
|                                                                             |
|   Context Formatter (answer_generation.py)                                           |
|     └── Extract source spans within token budget (<= 4000 chars)            |
|          │                                                                  |
|          ▼                                                                  |
|   Local LLM (Qwen/Qwen3-0.6B)                                               |
|     ├── System prompt enforcing strict grounding                            |
|     ├── Thinking tags disabled (<think>...</think> stripped)                |
|     └── Structured JSON output conforming to Pydantic models                |
+-----------------------------------------------------------------------------+
```

### Components

1. **`src/models.py`**: Pydantic v2 data models (`MinimalSource`, `UnansweredQuestion`, `AnsweredQuestion`, `RagDataset`, `MinimalSearchResults`, `MinimalAnswer`, `StudentSearchResults`, `StudentSearchResultsAndAnswer`) ensuring schema validation and strict JSON compliance across CLI outputs.
2. **`src/chunking.py`**: Domain-specific document segmenters that respect code semantics and document hierarchy while strictly guaranteeing chunk spans $\le 2000$ characters.
3. **`src/indexing.py`**: Traverses the corpus, generates text chunks with exact file offsets, extracts enriched tokens, and persists the index.
4. **`src/retriever.py`**: Evaluates queries against the corpus using BM25Okapi ranking with zero-match degenerate input protection.
5. **`src/answer_generation.py`**: Formats retrieved evidence into a grounded prompt and manages CPU inference with `Qwen/Qwen3-0.6B`.
6. **`src/evaluation.py`**: Computes Recall@k using character-range Intersection over Union ($\text{IoU} \ge 0.05$) matching against ground-truth source spans.
7. **`src/__main__.py`**: Exposes the complete CLI using Python Fire with graceful exception handling and `tqdm` progress monitoring.

---

## Chunking Strategy

Standard fixed-character chunking breaks code and markdown sentences mid-word or mid-function, destroying syntactic and semantic coherence. This project implements two specialized chunking strategies:

### 1. Python Code Chunking (`chunk_python`)
- **Logical boundaries**: Splits source files at top-level construct boundaries (`def `, `class `, `async def `, `@decorator`).
- **Packing**: Consecutive small blocks are packed into a single chunk up to `--max_chunk_size` (default: 2000 characters).
- **Oversized construct splitting**: If an individual function or class exceeds 2000 characters, it is cleanly subdivided along newline boundaries.
- **Span preservation**: The start and end character offsets in the original file are tracked exactly.

### 2. Markdown & Documentation Chunking (`chunk_markdown`)
- **Logical boundaries**: Splits documents on Markdown header boundaries (`# `, `## `, `### `) and blank lines (paragraph breaks).
- **Packing**: Related paragraphs and subheadings are merged up to the 2000-character ceiling.
- **Guarantee**: No chunk ever exceeds 2000 characters, ensuring 100% compliance with the moulinette context window threshold.

---

## Retrieval Method

### Algorithm: BM25Okapi
The retrieval engine uses BM25Okapi, a probabilistic term-matching algorithm superior to basic TF-IDF. 
BM25 calculates the relevance of a document $D$ to a query $Q$ using:

$$\text{score}(D, Q) = \sum_{q \in Q} \text{IDF}(q) \cdot \frac{f(q, D) \cdot (k_1 + 1)}{f(q, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

- **Term frequency saturation ($k_1 = 1.5$)**: Repeated occurrences of a term provide diminishing returns, avoiding domination by files that repeat a keyword.
- **Document length normalization ($b = 0.75$)**: Compensates for long files by normalizing against average chunk length.

### Identifier Tokenization & Path Enrichment
Code queries often mention composite tokens (e.g. `openai_compatible_server` or `getChatCompletion`).
1. **Compound splitting**:
   - `snake_case` words are decomposed (e.g., `openai_api_server` yields `openai`, `api`, `server`, and the full string).
   - `camelCase` words are decomposed (e.g., `apiServer` yields `api`, `server`).
2. **Filepath token enrichment**:
   - Directory and file names (e.g., `vllm/entrypoints/openai/api_server.py`) are tokenized and appended to the chunk's bag of words. This guarantees that queries asking about specific files or modules score highly even if the chunk text itself does not repeat the filename.

---

## Performance Analysis

All benchmarks were evaluated on the reference public datasets on standard campus-equivalent CPU hardware.

### 1. Retrieval Quality (Recall@k)
The evaluation metric measures the fraction of ground-truth sources retrieved in the top-$k$ results with $\text{IoU} \ge 0.05$ within the exact source file.

| Dataset | Metric | Subject Threshold | Achieved Score | Margin / Status |
|---|---|:---:|:---:|:---:|
| **Documentation (`dataset_docs_public.json`)** | Recall@1 | - | **62.0%** | - |
| **Documentation (`dataset_docs_public.json`)** | Recall@3 | - | **77.0%** | - |
| **Documentation (`dataset_docs_public.json`)** | **Recall@5** | **$\ge$ 80%** | **82.0%** | **+2.0% (PASSED)** |
| **Documentation (`dataset_docs_public.json`)** | Recall@10 | - | **87.0%** | - |
| **Source Code (`dataset_code_public.json`)** | Recall@1 | - | **40.4%** | - |
| **Source Code (`dataset_code_public.json`)** | Recall@3 | - | **56.6%** | - |
| **Source Code (`dataset_code_public.json`)** | **Recall@5** | **$\ge$ 50%** | **69.7%** | **+19.7% (PASSED)** |
| **Source Code (`dataset_code_public.json`)** | Recall@10 | - | **78.8%** | - |

### 2. Runtime Benchmarks

| Metric | Allowed Maximum | Measured Performance | Status |
|---|:---:|:---:|:---:|
| **Full Corpus Indexing Time** | $\le 300\text{ s}$ (5 min) | **~12 seconds** | **PASSED (25x faster)** |
| **Retrieval Throughput (200 questions)** | $\le 90\text{ s}$ | **~6.5 seconds** | **PASSED (13x faster)** |

---

## Design Decisions & Trade-offs

1. **BM25 vs. Dense Vector Embeddings (for baseline mandatory retrieval)**:
   - *Choice*: BM25Okapi over neural embeddings.
   - *Rationale*: BM25 indexes the entire 2,000-file repository in under 15 seconds on a CPU without requiring multi-gigabyte vector model weights, while achieving 82% docs recall and 69.7% code recall. Dense neural embeddings on CPU are order-of-magnitude slower to index and search, and often struggle with exact symbol name matching (e.g. specific function or parameter names).
2. **Sub-word Tokenization without Heavy Dependencies**:
   - *Choice*: Regex-based identifier splitting (`snake_case` + `camelCase`) directly in pure Python.
   - *Rationale*: Eliminates external heavy tokenizer overhead while preserving exact variable names alongside component keywords.
3. **Chunk Size Capped at 2000 Characters**:
   - *Choice*: Default of 2000 characters packed to maximum density.
   - *Trade-off*: Smaller chunks (e.g. 500 chars) increase retrieval precision but fragment function contexts; larger chunks provide more context but exceed the 2000-char moulinette limit and risk diluting term frequencies. Packing to ~2000 characters maximized Recall@5.
4. **Context Budgeting for `Qwen3-0.6B`**:
   - *Choice*: Truncate context at 4,000 characters and disable generation `<think>` tokens.
   - *Rationale*: Keeps prompt token length small enough to ensure fast CPU inference (<1-2s per answer) while maintaining sufficient grounding text.

---

## Challenges Faced

1. **Exact Character Index Preservation**:
   - When splitting blocks and packing them, whitespace between consecutive blocks could cause character offsets to drift.
   - *Solution*: Maintained exact file offsets by reading the raw file content once and calculating start and end offsets directly against original file slices.
2. **Handling Degenerate and Malformed Inputs**:
   - An empty query `""`, random gibberish `"asdfghjkl"`, or missing files previously risked unhandled exceptions or returning random files with score 0.0.
   - *Solution*: Wrapped all CLI endpoints in defensive try/except blocks, checked for positive BM25 scores before returning results, and validated datasets with Pydantic.
3. **Mypy Static Typing & Stubs**:
   - Third-party packages (`rank_bm25`, `fire`) lack inline type stubs.
   - *Solution*: Configured `types-tqdm` and explicit type overrides in `pyproject.toml`, achieving full passing status under `mypy . --strict`.

---

## Instructions & Setup

### Requirements
- Python 3.10+
- `uv` package manager

### Installation

Clone the repository and install all dependencies:
```bash
uv sync
```

### Makefile Rules

The included `Makefile` provides the standard interface:
- `make install`: Install project dependencies using `uv sync`.
- `make run ARGS="<command>"`: Execute the main script via Python.
- `make debug ARGS="<command>"`: Run the main script under Python's built-in `pdb` debugger.
- `make clean`: Clean temporary cache files (`__pycache__`, `.mypy_cache`).
- `make lint`: Run code quality checks (`flake8` and `mypy` with project flags).
- `make lint-strict`: Run strict type checking (`flake8` and `mypy --strict`).

---

## Example Usage

### 1. Ingest & Index the Corpus
```bash
uv run python -m src index --max_chunk_size 2000
```

### 2. Single Query Search
```bash
uv run python -m src search "How to configure OpenAI server?" --k 10
```

### 3. Batch Search over a Dataset
```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### 4. Single Query Answer Generation
```bash
uv run python -m src answer "How to configure OpenAI server?" --k 10
```

### 5. Batch Answer Generation over Search Results
```bash
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

### 6. Evaluate Retrieval Recall Locally
```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

---

## Bonus Features

Four lightweight bonus features were added while keeping the mandatory BM25 pipeline fast and unchanged by default:

1. **Semantic Embeddings (`src/semantic.py`)**: Uses `sentence-transformers/all-MiniLM-L6-v2` on CPU via the existing `transformers` + `torch` + `numpy` stack (mean pooling + L2 normalization). Vectors are saved to `data/processed/embeddings.npy`.
   ```bash
   uv run python -m src index --semantic
   uv run python -m src search "How to configure OpenAI server?" --k 10 --mode semantic
   ```
2. **Hybrid Retrieval (`src/retriever.py`)**: Combines BM25 lexical rankings and semantic vector rankings using Reciprocal Rank Fusion (`1 / (60 + rank)`).
   ```bash
   uv run python -m src search "How to configure OpenAI server?" --k 10 --mode hybrid
   uv run python -m src search_dataset \
     --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
     --k 10 --mode hybrid \
     --save_directory data/output/search_results/UnansweredQuestions
   ```
3. **Incremental Indexing (`src/indexing.py`)**: Tracks per-file `st_mtime_ns` inside `index.pkl`. Re-running `index` skips unchanged files and only re-chunks/re-tokenizes modified or new files while dropping deleted ones.
   ```bash
   uv run python -m src index
   ```
4. **Caching (`src/retriever.py`, `src/semantic.py`)**:
   - **In-memory cache**: Loaded index, BM25 object, and embeddings are reused in memory until their file modification time changes.
   - **On-disk query cache**: Repeated CLI queries are cached in `data/processed/query_cache.json` and automatically invalidated when the index or embeddings change.

### Bonus Retrieval Benchmark (Public Datasets)

| Mode | Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---|:---:|:---:|:---:|:---:|
| `bm25` (default) | Docs | 0.600 | 0.780 | **0.820** | 0.880 |
| `semantic` (`all-MiniLM-L6-v2`) | Docs | 0.350 | 0.490 | 0.580 | 0.640 |
| `hybrid` (RRF) | Docs | 0.500 | 0.700 | 0.740 | 0.810 |
| `bm25` (default) | Code | 0.354 | 0.576 | **0.636** | 0.727 |
| `semantic` (`all-MiniLM-L6-v2`) | Code | 0.212 | 0.364 | 0.374 | 0.495 |
| `hybrid` (RRF) | Code | 0.354 | 0.525 | 0.616 | 0.747 |

*Takeaway:* `hybrid` substantially outperforms pure `semantic` (+16% Recall@5 on docs, +24% on code), while path-enriched `bm25` remains the strongest default because vLLM questions rely heavily on exact API/file identifiers and `all-MiniLM-L6-v2` truncates chunks at 256 tokens.

---

## Resources & AI Usage

### References
- Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Information Retrieval, 11(4).
- Lewis, P. et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS 2020.
- Qwen Team (2024). *Qwen2.5 / Qwen3 Technical Report*. Alibaba Group.
- Pydantic Documentation: https://docs.pydantic.dev/
- Python Fire Guide: https://github.com/google/python-fire

### AI Usage Disclosure
In compliance with the 42 AI instructions:
- **Architecture Exploration & Brainstorming**: AI was used to compare BM25 parameter tuning ($k_1, b$) and discuss strategies for sub-word token splitting of source code identifiers.
- **Code Linting & Type Annotations**: AI assisted in identifying untyped third-party library boundaries for `mypy --strict` compliance.
- **Validation**: All logic, character span indexing, IoU calculations, and CLI commands were thoroughly reviewed, manually tested, and benchmarked against the public datasets to guarantee full personal comprehension and peer-defense readiness.
