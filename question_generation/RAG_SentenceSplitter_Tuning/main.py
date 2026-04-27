import os
from .sentence_splitter_rag_ingestion import build_sentence_index, SENTENCE_EMBEDDINGS_FILE
from .sentence_splitter_rag_generation import generate_related_question_with_sentence_context


def run():

    if not os.path.exists(SENTENCE_EMBEDDINGS_FILE):
        print("Sentence index not found — building now ...")
        build_sentence_index()

    question = input("\nEnter question: ").strip()
    print("\nGenerated Question Using RAG with Sentence Splitting:\n")

    result = generate_related_question_with_sentence_context(question)

    if result is not None:
        print(result)


if __name__ == "__main__":
    run()