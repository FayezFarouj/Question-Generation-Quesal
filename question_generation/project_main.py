from RAG_FixedSize.main import run as run_rag
from LLM_with_wiki.main import run as run_wiki
from LLM_no_context.main import run as run_llm
from RAG_SentenceSplitter_Tuning.main import run as run_ragsentence


def main():

    while True:
        print("\nChoose a process:\n")
        print("1 - RAG with Fixed-Size Chunking")
        print("2 - RAG with Sentence Splitting")
        print("3 - Context from Wikipedia Titles")
        print("4 - No context")

        choice = input("\nEnter choice: ")

        if choice == "1":
            run_rag()

        if choice == '2':
            run_ragsentence()
            
        elif choice == "3":
            run_wiki()

        elif choice == "4":
            run_llm()

        elif choice == "0":
            print("Goodbye.")
            break


if __name__ == "__main__":
    main()