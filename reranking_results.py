from clients.claude import ClaudeClient
from clients.voyage_ai import VoyageClient
from utils.bm25 import BM25Index
from utils.chunking import Chunker
from utils.retriever import Retriever
from utils.text_vector import VectorIndex

if __name__ == "__main__":

    text_chunker = Chunker()
    voyage = VoyageClient()
    claude = ClaudeClient()

    # 1. Chunk the document
    with open("report.md", "r") as f:
        doc = f.read()

    doc_chunks = text_chunker.chunk_by_section(doc)

    # 2. Create both indexes and combine them in a retriever that reranks with Claude
    vector_index = VectorIndex(embedding_fn=voyage.generate_embedding)
    bm25_index = BM25Index()
    retriever = Retriever(bm25_index, vector_index, reranker_fn=claude.rerank)

    # 3. Add all chunks to both indexes, embedding them in a single request
    retriever.add_documents([{"content": chunk} for chunk in doc_chunks])

    # 4. Get the user query
    user_query = "What did the eng team do with INC-2023-Q4-011?"

    # 5. Search both indexes, merge the results and rerank the 2 best chunks
    results = retriever.search(user_query, 2)

    # 6. Present results, most relevant first (the scores are from before reranking)
    for doc, score in results:
        print(score, "\n", doc["content"], "\n---\n")
