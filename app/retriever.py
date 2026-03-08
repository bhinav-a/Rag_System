from sentence_transformers import SentenceTransformer
import chromadb
import os

# Load embedding model once (global)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Persistent storage directory
CHROMA_DIR = "chroma_db"


def create_vector_store(chunks):
    """
    Creates or loads persistent Chroma collection
    and stores embeddings with metadata.
    """

    # Ensure persistence directory exists
    os.makedirs(CHROMA_DIR, exist_ok=True)

    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Get or create collection safely
    collection = client.get_or_create_collection("rag_docs")

    # Prepare data
    documents = [chunk["content"] for chunk in chunks]
    ids = [str(i) for i in range(len(documents))]
    metadatas = [
        {
            "document": chunk["document"],
            "page": chunk["page"]
        }
        for chunk in chunks
    ]

    # Generate embeddings
    embeddings = model.encode(
        documents,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True   # improves cosine similarity
    )

    # Add to collection
    collection.add(
        documents=documents,
        embeddings=embeddings.tolist(),
        ids=ids,
        metadatas=metadatas
    )

    return collection


def vector_search(collection, query, top_k=15):
    """
    Performs semantic vector search.
    Increased default top_k to 10 for better recall.
    """

    query_embedding = model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results