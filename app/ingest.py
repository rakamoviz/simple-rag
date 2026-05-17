# app/ingest.py

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from config import DATA_PATH, CHUNK_SIZE, CHUNK_OVERLAP, EMBED_MODEL, VECTOR_DB_PATH


def ingest():
    print("Loading documents...")
    loader = TextLoader(DATA_PATH)
    documents = loader.load()

    print("Splitting text...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    docs = splitter.split_documents(documents)

    print("Creating embeddings...")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    print("Building FAISS index...")
    vectorstore = FAISS.from_documents(docs, embeddings)

    print("Saving index...")
    vectorstore.save_local(VECTOR_DB_PATH)

    print("✅ Ingestion complete!")


if __name__ == "__main__":
    ingest()