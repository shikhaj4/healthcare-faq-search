import chromadb, os
from sentence_transformers import SentenceTransformer
from .config import CHROMA_DIR, EMBED_MODEL
from .rerank import rerank
from .generate import generate
import re
_embedder = SentenceTransformer(EMBED_MODEL)

def query(user_query: str, chunking_strategy: str = "sliding"):
    persist_dir = os.path.join(CHROMA_DIR, chunking_strategy)
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection("healthcare_faqs")
    query_emb = _embedder.encode([user_query])[0]
    results = collection.query(query_embeddings=[query_emb], n_results=5)

    retrieved = []
    for doc, dist in zip(results["documents"][0], results["distances"][0]):
        if isinstance(doc, str):
            score = 1 - dist
            retrieved.append({"text": doc, "score": float(score)})

    reranked = rerank(user_query, retrieved)
    top_context = "\n\n".join([remove_question_text(r["text"]) for r in reranked[:3]])
    answer = generate(top_context, user_query)
    return {"reranked": reranked, "answer": answer}


def remove_question_text(text):
    # remove the first line if it looks like a question
    lines = text.strip().splitlines()
    if lines and "?" in lines[0]:
        lines = lines[1:]
    cleaned = re.sub(r"\b(question|asked|query)\b.*?:", "", " ".join(lines), flags=re.I)
    return cleaned.strip()