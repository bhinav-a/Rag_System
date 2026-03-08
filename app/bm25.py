from rank_bm25 import BM25Okapi

def build_bm25(chunks):
    tokenized_corpus = [chunk["content"].split() for chunk in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    return bm25

def bm25_search(bm25, chunks, query, top_k=5):
    tokenized_query = query.split()
    scores = bm25.get_scores(tokenized_query)

    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    return [chunks[i] for i in top_indices]