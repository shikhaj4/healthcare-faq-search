import nltk
from nltk.tokenize import sent_tokenize
nltk.download('punkt', quiet=True)

def clean_text(text):
    return ' '.join(text.replace('\n', ' ').split())

def sliding_chunker(text, window=100, overlap=20):
    words = text.split()
    chunks = []
    for i in range(0, len(words), window - overlap):
        chunk = ' '.join(words[i:i + window])
        chunks.append(chunk)
        if i + window >= len(words):
            break
    return chunks

def sentence_chunker(text, min_len=50):
    sents = sent_tokenize(text)
    merged, current = [], ""
    for s in sents:
        if len(current) + len(s) < min_len:
            current += " " + s
        else:
            if current:
                merged.append(current.strip())
            current = s
    if current:
        merged.append(current.strip())
    return merged

def paragraph_chunker(text, max_len=500):
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    for p in paras:
        if len(p) > max_len:
            mid = len(p)//2
            chunks.extend([p[:mid], p[mid:]])
        else:
            chunks.append(p)
    return chunks
