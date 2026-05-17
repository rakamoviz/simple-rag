# app/config.py

LLM_MODEL = "phi3:mini"         # small ~3GB
EMBED_MODEL = "nomic-embed-text"  # lightweight embeddings

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

VECTOR_DB_PATH = "faiss_index"
DATA_PATH = "data/docs.txt"