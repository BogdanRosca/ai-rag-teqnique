# ai-rag-teqnique

Exploration of Retrieval-Augmented Generation (RAG) systems, following section 6 of
[Building with the Claude API by Anthropic](https://www.linkedin.com/learning/building-with-the-claude-api-by-anthropic)
on LinkedIn Learning.

The section covers text chunking, embeddings, and vector databases, then addresses the
limits of semantic search with multi-index pipelines and reranking for higher accuracy.

## Current status

Two example scripts search `report.md`, a sample report. Both split it into chunks, one per `## `
section, and print the 2 best matches for a question. Lower scores mean a better match.

| Script | Search type | How it works | API key |
|--------|-------------|--------------|---------|
| `semantic_search.py` | Semantic | Embeds the chunks and the question with Voyage AI (`voyage-3-large`), then compares them by cosine distance | Voyage AI |
| `bm25.py` | Lexical | Ranks chunks with BM25 by the terms they share with the question, giving rare terms more weight | None |

The scores of the two scripts are on different scales, so they can't be compared directly.

Not implemented yet: combining both searches, reranking, contextual retrieval, and generating an answer with Claude.

## Requirements

- Python 3.10 or newer (developed with 3.13)
- A [Voyage AI](https://dash.voyageai.com/) API key, for semantic search only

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
| `VOYAGE_API_KEY` | For `semantic_search.py` | Generating embeddings |
| `ANTHROPIC_API_KEY` | Not yet | Generating answers with Claude (planned) |

## Usage

With the virtual environment activated, run from the project root:

```sh
python bm25.py             # lexical search, no API key needed
python semantic_search.py  # semantic search, needs VOYAGE_API_KEY
```

To ask something else, change `user_query` in the script. To search another document, replace
`report.md` with a Markdown file that uses `## ` headings for its sections.

Neither index is saved to disk, so each run rebuilds it. For `semantic_search.py`, that means
embedding the whole document again through the Voyage AI API.

## Project structure

| Path | Purpose |
|------|---------|
| `semantic_search.py` | Example: semantic search with embeddings |
| `bm25.py` | Example: lexical search with BM25 |
| `clients/voyage_ai.py` | `VoyageClient`: generates embeddings with Voyage AI |
| `utils/chunking.py` | `Chunker`: splits a Markdown document by section |
| `utils/text_vector.py` | `VectorIndex`: stores vectors and searches by cosine or euclidean distance |
| `utils/bm25.py` | `BM25Index`: stores documents and searches them by keyword |
| `report.md` | Sample document to search |
| `.env.example` | Template for the API keys |

## Troubleshooting

- **`No matching distribution found for anthropic>=2.25.0`**: the virtual environment uses Python 3.9 or older.
  Recreate it with a newer version.
- **`command not found: python`**: the virtual environment is not activated. Run `source .venv/bin/activate`.
