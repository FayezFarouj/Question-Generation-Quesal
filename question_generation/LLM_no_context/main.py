from .no_context_question_generation import generate_related_question_no_context

def run():
    
    question = input("Enter question: ")

    print("\nGenerated Question Without Context:\n")
    result = generate_related_question_no_context(question)
    print(result)
        

if __name__ == "__main__":
    run()