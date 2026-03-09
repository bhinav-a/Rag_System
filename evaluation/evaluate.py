import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'app'))
from datetime import datetime
import json
from rag_pipeline import run_rag
from bm25 import build_bm25
from ingestion import process_all_pdfs
import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np

# Semantic similarity model (same one used in retriever)
sim_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def keyword_overlap(expected, predicted):
    """Calculate the fraction of important words in expected that appear in predicted."""
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "it", "its", "of",
                  "in", "to", "for", "and", "or", "that", "this", "with", "by", "on",
                  "as", "at", "from", "which", "be", "has", "have", "had", "not", "but"}
    expected_words = set(expected.lower().split()) - stop_words
    predicted_words = set(predicted.lower().split()) - stop_words
    if not expected_words:
        return 0.0
    return len(expected_words & predicted_words) / len(expected_words)


def faithfulness_score(answer, retrieved_chunks):
    """
    Simple grounding check:
    Measures how much of answer appears in retrieved context.
    """
    context_text = " ".join([chunk["content"].lower() for chunk in retrieved_chunks])
    answer_words = set(answer.lower().split())

    if not answer_words:
        return 0.0

    supported = sum(1 for word in answer_words if word in context_text)
    return supported / len(answer_words)
def evaluate():
    with open("evaluation/golden_dataset.json", "r") as f:
        dataset = json.load(f)

    # Load existing ChromaDB collection
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection("rag_docs")

    chunks = process_all_pdfs()
    bm25 = build_bm25(chunks)

    SIMILARITY_THRESHOLD = 0.6  # Cosine similarity threshold to count as correct
    correct = 0
    total_sim = 0.0
    total_keyword = 0.0
    results = []

    for i, item in enumerate(dataset):
        predicted, retrieved_chunks = run_rag(collection, bm25, chunks, item["question"])
        faith_score = faithfulness_score(predicted, retrieved_chunks)
        # Compute semantic similarity
        emb_expected = sim_model.encode(item["answer"], normalize_embeddings=True)
        emb_predicted = sim_model.encode(predicted, normalize_embeddings=True)
        sim_score = cosine_similarity(emb_expected, emb_predicted)

        # Compute keyword overlap
        kw_score = keyword_overlap(item["answer"], predicted)

        is_correct = (
        sim_score >= 0.6
        and kw_score >= 0.25
        and faith_score >= 0.5
        )

        if is_correct:
            correct += 1

        total_sim += sim_score
        total_keyword += kw_score

        status = "PASS" if is_correct else "FAIL"
        source = item.get("source_doc", "N/A")

        print(f"\n[{i+1}/{len(dataset)}] [{status}] (Source: {source})")
        print(f"  Question:  {item['question']}")
        print(f"  Expected:  {item['answer'][:150]}...")
        print(f"  Predicted: {predicted[:150]}...")
        print(f"  Similarity: {sim_score:.4f} | Keyword Overlap: {kw_score:.2%}")

        results.append({
            "question": item["question"],
            "expected": item["answer"],
            "predicted": predicted,
            "source_doc": source,
            "similarity": round(float(sim_score), 4),
            "keyword_overlap": round(float(kw_score), 4),
            "correct": bool(is_correct)
        })

    # Summary
    accuracy = correct / len(dataset)
    avg_sim = total_sim / len(dataset)
    avg_kw = total_keyword / len(dataset)

    print("\n" + "=" * 60)
    print(f"RESULTS SUMMARY")
    print(f"=" * 60)
    print(f"  Total Questions:      {len(dataset)}")
    print(f"  Correct (sim >= {SIMILARITY_THRESHOLD}):  {correct}")
    print(f"  Accuracy:             {accuracy:.2%}")
    print(f"  Avg Semantic Sim:     {avg_sim:.4f}")
    print(f"  Avg Keyword Overlap:  {avg_kw:.2%}")
    print(f"=" * 60)

    MIN_ACCEPTABLE_ACCURACY = 0.75

    if accuracy < MIN_ACCEPTABLE_ACCURACY:
        print("\n❌ Evaluation failed. Accuracy below threshold.")
        exit(1)
    else:
        print("\n✅ Evaluation passed.")
        exit(0)

if __name__ == "__main__":
    evaluate()
