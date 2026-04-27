from .wiki_question_generation import generate_related_question_wiki_mcq

def run():
    
    question = input("Enter question: ")

    print("\nGenerated Question With Context From Wikipedia Titles:\n")
    result = generate_related_question_wiki_mcq(question)
    print(result)
        

if __name__ == "__main__":
    run()