from clients.voyage_ai import VoyageClient
from utils.chunking import Chunker
from utils.text_vector import VectorIndex

if __name__ == "__main__":

    text_chunker = Chunker()
    text_vector = VectorIndex()
    voyage = VoyageClient()


    # 1. Chunk the document
    with open("report.md", "r") as f:
        doc = f.read()

    doc_chunks = text_chunker.chunk_by_section(doc)

    # 2. Generate text empeddings 
    embeddings = voyage.generate_embedding(doc_chunks)

    # 3. Create a text vector for each embedding
    for embedding, chunk in zip(embeddings, doc_chunks):
        text_vector.add_vector(embedding, {"content": chunk})

    # 4. Generate embedding for the user query
    user_query = "What were the main achievements of the engineering department last year ?"
    user_query_embedding = voyage.generate_embedding(user_query)

    # 5. Search the text vectors and return the 2 most relevant 
    results = text_vector.search(user_query_embedding, 2) 

    # 6. Present results
    for doc, distance in results:
        print(distance, "\n", doc["content"])