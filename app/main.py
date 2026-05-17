# app/main.py

from rag import build_rag_chain


def run():
    print("Starting RAG app...")
    rag = build_rag_chain()

    while True:
        query = input("\nAsk a question (or 'exit'): ")

        if query.lower() == "exit":
            break

        response = rag.invoke(query)
        print("\nAnswer:\n", response)


if __name__ == "__main__":
    run()