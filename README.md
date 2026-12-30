# ai-rag-teqnique

Exploration of Retrieval-Augmented Generation (RAG) systems, following section 6 of
[Building with the Claude API by Anthropic](https://www.linkedin.com/learning/building-with-the-claude-api-by-anthropic)
on LinkedIn Learning.

The section covers text chunking, embeddings, and vector databases, then addresses the
limits of semantic search with multi-index pipelines and reranking for higher accuracy.

## Current status

Four example scripts search `report.md`, a sample report. Each splits it into chunks, one per `## `
section, and prints the 2 best matches for a question.

| Script | Search type | How it works | Better score | API key |
|--------|-------------|--------------|--------------|---------|
| `semantic_search.py` | Semantic | Embeds the chunks and the question with Voyage AI (`voyage-3-large`), then compares them by cosine distance | Lower | Voyage AI |
| `bm25.py` | Lexical | Ranks chunks with BM25 by the terms they share with the question, giving rare terms more weight | Lower | None |
| `multi_intex_search.py` | Multi-index | Runs both searches and merges their rankings with Reciprocal Rank Fusion (RRF) | Higher | Voyage AI |
| `reranking_results.py` | Multi-index with reranking | Runs the multi-index search, then asks Claude (`claude-opus-5-6`) to order the 2 merged results by relevance | See below | Voyage AI and Anthropic |

The scores are on different scales, so they can't be compared between scripts.
`reranking_results.py` prints the most relevant result first, but its scores are from before reranking.

Not implemented yet: contextual retrieval, and generating an answer with Claude.

## Requirements

- Python 3.10 or newer (developed with 3.13)
- A [Voyage AI](https://dash.voyageai.com/) API key, for every script except `bm25.py`
- An [Anthropic](https://platform.claude.com/) API key, for reranking only

## Installation

```sh
git clone https://github.com/BogdanRosca/ai-rag-teqnique.git
cd ai-rag-teqnique
```

Create the virtual environment with [uv](https://docs.astral.sh/uv/), which downloads Python 3.13 if needed:

```sh
uv venv --python 3.13 --seed .venv
```

Or, if Python 3.13 is already installed:

```sh
python3.13 -m venv .venv
```

Then activate it and install the dependencies:

```sh
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

```sh
cp .env.example .env
```

Fill in your keys in `.env`, which is ignored by Git:

| Variable | Needed | Used for |
|----------|--------|----------|
| `VOYAGE_API_KEY` | For every script except `bm25.py` | Generating embeddings |
| `ANTHROPIC_API_KEY` | For `reranking_results.py` | Reranking results with Claude |

## Usage

With the virtual environment activated, run from the project root:

```sh
python bm25.py                # lexical search, no API key needed
python semantic_search.py     # semantic search, needs VOYAGE_API_KEY
python multi_intex_search.py  # both combined, needs VOYAGE_API_KEY
python reranking_results.py   # combined and reranked, needs VOYAGE_API_KEY and ANTHROPIC_API_KEY
```

To ask something else, change `user_query` in the script. To search another document, replace
`report.md` with a Markdown file that uses `## ` headings for its sections.

The indexes are not saved to disk, so each run rebuilds them. The scripts that use Voyage AI embed the
whole document again and make 2 Voyage AI requests per run. `reranking_results.py` also makes 1 request to Claude.

## Project structure

| Path | Purpose |
|------|---------|
| `semantic_search.py` | Example: semantic search with embeddings |
| `bm25.py` | Example: lexical search with BM25 |
| `multi_intex_search.py` | Example: both searches combined |
| `reranking_results.py` | Example: both searches combined, then reranked by Claude |
| `clients/voyage_ai.py` | `VoyageClient`: generates embeddings with Voyage AI |
| `clients/claude.py` | `ClaudeClient`: reranks search results with Claude |
| `utils/chunking.py` | `Chunker`: splits a Markdown document by section |
| `utils/text_vector.py` | `VectorIndex`: stores vectors and searches by cosine or euclidean distance |
| `utils/bm25.py` | `BM25Index`: stores documents and searches them by keyword |
| `utils/retriever.py` | `Retriever`: searches several indexes and merges the results with RRF, with optional reranking |
| `report.md` | Sample document to search |
| `.env.example` | Template for the API keys |

## Troubleshooting

- **`No matching distribution found for anthropic>=2.25.0`**: the virtual environment uses Python 3.9 or older.
  Recreate it with a newer version.
- **`command not found: python`**: the virtual environment is not activated. Run `source .venv/bin/activate`.
- **`RateLimitError` from Voyage AI**: accounts without a payment method are limited to 3 requests per minute.
  Wait a minute and try again, or add a payment method.
