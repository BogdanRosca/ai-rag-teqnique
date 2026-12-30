from clients.voyage_ai import VoyageClient
from utils.bm25 import BM25Index
from utils.chunking import Chunker
from utils.retriever import Retriever
from utils.text_vector import VectorIndex

if __name__ == "__main__":

    text_chunker = Chunker()
    voyage = VoyageClient()

    # 1. Chunk the document
    with open("report.md", "r") as f:
        doc = f.read()

    doc_chunks = text_chunker.chunk_by_section(doc)

    # 2. Create both indexes and combine them in a retriever
    vector_index = VectorIndex(embedding_fn=voyage.generate_embedding)
    bm25_index = BM25Index()
    retriever = Retriever(bm25_index, vector_index)

    # 3. Add all chunks to both indexes, embedding them in a single request
    retriever.add_documents([{"content": chunk} for chunk in doc_chunks])

    # 4. Get the user query
    user_query = "What happende with incident INC-2023-Q4-011 ?"

    # 5. Search both indexes and return the 2 most relevant chunks
    results = retriever.search(user_query, 2)

    # 6. Present results (a higher score is a better match)
    for doc, score in results:
        print(score, "\n", doc["content"])
