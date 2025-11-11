Healthcare FAQs Search System



Goal:

To build an AI-powered healthcare question-answering system that retrieves semantically similar cases and generates concise medical guidance using open-source models.



System Architecture

1. Embedding Layer:

Cleans and chunks text (sliding, sentence, paragraph)

Encodes using SentenceTransformer

Stores embeddings in Chroma vector DB


2. Search Layer:

Retrieves top-k similar chunks

Re-ranks with cross-encoder (MiniLM-L-6-v2)

Caches future queries (optional)


3. Generative Layer:

Flan-T5 Base model generates concise, factual answers


Challenges & Future Work

1. Sentence chunking produced overly small chunks. While paragraph chunking produced large chunks.

2) Added reranker to improve semantic coherence.

Future: integrate caching and metrics like Recall@K, latency tracking.

Conclusion

-> Fully functional multi-layered RAG system with experimentation support and open-source LLMs.


How to Run

pip install -r requirements.txt

python run_app.py


Then open: http://localhost:8501

