from sentence_transformers import CrossEncoder

cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query, retrieved_chunks):
    pairs = [(query, chunk["content"]) for chunk in retrieved_chunks]
    scores = cross_encoder.predict(pairs)

    ranked = sorted(
        zip(retrieved_chunks, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return [item[0] for item in ranked[:5]]