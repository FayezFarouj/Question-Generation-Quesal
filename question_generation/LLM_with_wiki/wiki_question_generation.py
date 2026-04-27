import wikipedia
import textwrap
from google import genai

client = genai.Client(api_key="xxxx")

def get_related_wikipedia_titles(query, limit=100):

    wikipedia.set_lang('en')
    results = wikipedia.search(query)

    return results

def pretty_print(text, width=80):
    """
    Format and print text with line wrapping
    Args:
        text (str): The input text to format and print.
        width (int, optional): Maximum number of characters per line.
            Defaults to 80.

    Returns:
        None
    """
    print(textwrap.fill(text, width=width))
    
def generate_related_question_wiki_mcq(input_question):
    """
    Args:
        input_question (str): The original user-provided open-ended question.

    Returns:
        None: The formatted generated question is printed directly via `pretty_print`.

    Raises:
        RuntimeError: If the generation API fails or returns an invalid response.

    Notes:
        - Relies on `retrieve_context` to fetch relevant lecture material.
        - Output formatting is enforced via prompt engineering rather than validation.
    """
    titles = get_related_wikipedia_titles(input_question)

    if len(titles) < 4:
        raise ValueError("Not enough related Wikipedia results.")


    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=f"""
        You are an assistant that doesn't make mistakes.
        If a reference model is presented to you, you follow it perfectly without making errors.
        
        Convert the following question into a computer science undergraduate level fill-in-the-blank question with multiple choices.
        You must strictly adhere to the following format without any errors:

        You MUST:
        - Find the correct answer that fits in the blank.
        - Select exactly 3 distracotrs options from the list below that are syntactically and contextually similar to the correct answer that you generated.
        - None of the distractors should be equal to the correct answer.
        - Do NOT modify option text.
        - Make sure the number of words in the distractors is not very differnet from the number of words in the correct answer.
        - There should be ONLY one correct answers in the options, all the distractors should be incorrect answers.

        Available Wikipedia titles: {titles}

        STRICT FORMAT:
        > [Insert the new fill-in-the-blank question]
        a) [Option A]
        b) [Option B]
        c) [Option C]
        d) [Option D]
        *Correct Answer: [letter only]

        Please note that you are allowed to modif only the parts within brackets ([...]) in the format provided.
        
        Ensure that all fours options are distinct, syntactically and contextually similar to make it harder to spot the right answer.
        NOTE: if a code snippet is provided as a part of the question, it should be presented cleanly with respect to indentation.
        The question is: {input_question}
        """
    )
    return pretty_print(response.text)