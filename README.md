# ai-rag-teqnique

Exploration of Retrieval-Augmented Generation (RAG) systems, following section 6 of
[Building with the Claude API by Anthropic](https://www.linkedin.com/learning/building-with-the-claude-api-by-anthropic)
on LinkedIn Learning.

The section covers text chunking, embeddings, and vector databases, then addresses the
limits of semantic search with multi-index pipelines and reranking for higher accuracy.

## How the pieces fit together

**Indexing:** documents → chunks (optionally with added context) → vector index + BM25 index

**Querying:** question → search both indexes → merge results → rerank → prompt Claude with the top chunks

## Section 6: Retrieval-Augmented Generation

| # | Lesson | Duration | Key idea |
|---|--------|----------|----------|
| 1 | Introducing retrieval-augmented generation | 5m 51s | Put only the relevant parts of large documents in the prompt |
| 2 | Text chunking strategies | 13m 8s | Split documents into pieces that stay meaningful on their own |
| 3 | Text embeddings | 4m 2s | Represent text as vectors so similar meanings can be compared |
| 4 | The full RAG flow | 8m | Chunk, embed, store, retrieve, generate |
| 5 | Implementing the RAG flow | 5m 12s | Build that flow in code with a vector database |
| 6 | BM25 lexical search | 10m | Match exact terms, such as IDs and names, that semantic search can miss |
| 7 | A multi-index RAG pipeline | 6m 45s | Combine semantic and lexical results |
| 8 | Reranking results | 6m 9s | Reorder the retrieved chunks by relevance to the question |
| 9 | Contextual retrieval | 6m 27s | Add document context to each chunk before indexing it |

Lesson titles and durations come from the course page; the key ideas are short summaries, not course text.

## Further learning

- *Understanding RAG*, taught by Harshit Tyagi
- *Chunking considerations*, taught by Yujian Tang
- *A multi-index RAG pipeline*, taught by Anthropic (lesson 7 above)
