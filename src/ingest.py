"""Convert healthcare_magic.json into embeddings and store in Chroma."""

import os, json
from typing import List
from sentence_transformers import SentenceTransformer
import chromadb
from .preprocess import clean_text, sliding_chunker, sentence_chunker, paragraph_chunker
from .config import CHROMA_DIR, EMBED_MODEL, BATCH_SIZE

def load_json(path: str):
    with open(path, 'r', encoding='utf8') as f:
        data = json.load(f)
    items = data if isinstance(data, list) else list(data.values())
    qa = []
    for it in items:
        q = it.get("input") or it.get("question", "")
        a = it.get("output") or it.get("answer", "")
        if not q or not a:
            continue
        qa.append({"question": clean_text(q), "answer": clean_text(a)})
    return qa

def build_chunks(qa_list: List[dict], strategy: str):
    texts, metas, ids = [], [], []
    for idx, qa in enumerate(qa_list):
        text = qa["question"] + "\n" + qa["answer"]
        if strategy == "sentence":
            chunks = sentence_chunker(text)
        elif strategy == "paragraph":
            chunks = paragraph_chunker(text)
        else:
            chunks = sliding_chunker(text)
        for i, ch in enumerate(chunks):
            cid = f"{idx}-{i}"
            texts.append(ch)
            metas.append({"orig_idx": idx})
            ids.append(cid)
    return texts, metas, ids

def ingest(input_path: str, chunking: str):
    persist_dir = os.path.join(CHROMA_DIR, chunking)
    os.makedirs(persist_dir, exist_ok=True)
    qa = load_json(input_path)
    print(f"Loaded {len(qa)} QA pairs")
    texts, metas, ids = build_chunks(qa, chunking)
    embedder = SentenceTransformer(EMBED_MODEL)
    client = chromadb.PersistentClient(path=persist_dir)
    col = client.get_or_create_collection("healthcare_faqs")
    for i in range(0, len(texts), BATCH_SIZE):
        emb = embedder.encode(texts[i:i+BATCH_SIZE], show_progress_bar=False, convert_to_numpy=True)
        col.add(ids=ids[i:i+BATCH_SIZE], documents=texts[i:i+BATCH_SIZE],
                metadatas=metas[i:i+BATCH_SIZE], embeddings=emb.tolist())
        print(f"Indexed {i+BATCH_SIZE}/{len(texts)}")
    print(f"✅ Ingestion complete for {chunking} strategy.")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--chunking", default="sliding")
    args = p.parse_args()
    ingest(args.input, args.chunking)
