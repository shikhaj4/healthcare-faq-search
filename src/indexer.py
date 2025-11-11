import chromadb
from .config import CHROMA_DIR

def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client, client.get_or_create_collection('healthcare_faqs')
