from ingestion import process_all_pdfs
from retriever import create_vector_store
from bm25 import build_bm25
from rag_pipeline import run_rag

def main():
    print("Processing documents...")
    chunks = process_all_pdfs()

    print("Building vector store...")
    collection = create_vector_store(chunks)

    print("Building BM25...")
    bm25 = build_bm25(chunks)

    print("RAG system ready!")

    while True:
        query = input("\nAsk a question (or type 'exit'): ")

        if query.lower() == "exit":
            break

        answer = run_rag(collection, bm25, chunks, query)
        print("\nAnswer:\n", answer)

if __name__ == "__main__":
    main()