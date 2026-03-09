from retriever import vector_search
from bm25 import bm25_search
from reranker import rerank

def hybrid_retrieve(collection, bm25, chunks, query):
    # Vector search
    vector_results = vector_search(collection, query, top_k=5)

    vector_chunks = []
    for i in range(len(vector_results["documents"][0])):
        vector_chunks.append({
            "content": vector_results["documents"][0][i],
            "document": vector_results["metadatas"][0][i]["document"],
            "page": vector_results["metadatas"][0][i]["page"]
        })

    # BM25 search
    bm25_results = bm25_search(bm25, chunks, query, top_k=5)

    # Merge + deduplicate
    combined = vector_chunks + bm25_results
    unique_chunks = {chunk["content"]: chunk for chunk in combined}.values()

    return list(unique_chunks)

def retrieve_and_rerank(collection, bm25, chunks, query):
    retrieved = hybrid_retrieve(collection, bm25, chunks, query)
    reranked = rerank(query, retrieved)
    return reranked

from generator import generate_answer

def run_rag(collection, bm25, chunks, query):
    top_chunks = retrieve_and_rerank(collection, bm25, chunks, query)
    answer = generate_answer(query, top_chunks)
    return answer, top_chunks