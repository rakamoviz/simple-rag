# app/rag.py

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from config import VECTOR_DB_PATH, LLM_MODEL, EMBED_MODEL


def build_rag_chain():
    # Embeddings
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)

    # Load vector DB
    vectorstore = FAISS.load_local(
        VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # LLM (chat-based)
    llm = ChatOllama(model=LLM_MODEL)

    # Prompt
    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant.

Use the context below if relevant, but you may also use your general knowledge.

Context:
{context}

Question:
{question}
"""
    )

    # Format retrieved docs into text
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # LCEL chain
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return rag_chain