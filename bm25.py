from utils.bm25 import BM25Index
from utils.chunking import Chunker

if __name__ == "__main__":

    bm25 = BM25Index()
    text_chunker = Chunker()

    # 1. Chunk the document
    with open("report.md", "r") as f:
        doc = f.read()

    doc_chunks = text_chunker.chunk_by_section(doc)

    # 2. Create a BM25 store and add each chunk to it
    for chunk in doc_chunks:
        bm25.add_document({"content": chunk})


    # 3. Get the user query
    user_query = "What happende with incident INC-2023-Q4-011 ?"
    
    # 4. Search the bm25 store 
    results = bm25.search(user_query, 2)

    # 5. Present results
    for doc, distance in results:
        print(distance, "\n", doc["content"])