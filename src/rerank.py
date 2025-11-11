from sentence_transformers import CrossEncoder

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
cross = CrossEncoder(RERANK_MODEL, max_length=512)

def rerank(query, docs):
    if not docs:
        return []
    pairs = [(query, d["text"]) for d in docs if isinstance(d["text"], str)]
    scores = cross.predict(pairs)
    for d, s in zip(docs, scores):
        d["score"] = float(s)
    return sorted(docs, key=lambda x: x["score"], reverse=True)
