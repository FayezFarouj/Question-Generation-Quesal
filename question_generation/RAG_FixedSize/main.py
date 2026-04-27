import os
from .fixed_size_rag_ingestion import build_index
from .fixed_size_rag_generation import generate_related_question_with_context
from .fixed_size_rag_retrieval import EMBEDDINGS_FILE


def run():

    if not os.path.exists(EMBEDDINGS_FILE):
        print("Fixed-size index not found — building now ...")
        build_index()

    question = input("Enter question: ")
    print("\nGenerated Question Using RAG with Fixed-Size Chunking:\n")
    result = generate_related_question_with_context(question)
    print(result)


if __name__ == "__main__":
    run()