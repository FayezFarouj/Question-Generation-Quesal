import os
import pdfplumber
import pickle
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def extract_text_from_pdf(path):
    """
    Extract all textual content from a PDF file.
    Iterates through each page of the PDF and concatenates extracted text
    into a single string.

    Args:
        path (str): Path to the PDF file.

    Returns:
        str: Extracted text content from the PDF. Returns an empty string
        if no text is found.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        pdfplumber.PDFSyntaxError: If the PDF file is corrupted or invalid.

    Notes:
        - Non-text elements (images, diagrams) are ignored.
        - Pages with no extractable text are skipped.
    """
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text

def create_chunks(text, chunk_size=512):
    """
    Split text into fixed-size word chunks.

    This function tokenizes the input text by whitespace and groups words
    into chunks of approximately equal size. These chunks are used for
    embedding and retrieval.

    Args:
        text (str): The input text to split.
        chunk_size (int, optional): Number of words per chunk.
            Defaults to 512.

    Returns:
        List[str]: A list of text chunks. Returns an empty list if input
        text is empty.

    Notes:
        - Chunking is word-based, not sentence-based.
        - Final chunk may contain fewer words than `chunk_size`.
    """
    words = text.split()
    if len(words) == 0:
        return []
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        chunks.append(chunk)
    return chunks

def process_lecture_folder(folder_path=None):
    """
    Process all PDF files in a lecture directory into text chunks.
    This function scans a directory for PDF files, extracts their text,
    splits the text into chunks, and aggregates all chunks into a single list.

    Args:
        folder_path (str, optional): Path to the folder containing lecture PDFs.
            Defaults to "../lectures/" relative to the current file.

    Returns:
        List[str]: A list of all text chunks extracted from the PDFs.
        Returns an empty list if no valid PDFs are found.

    Notes:
        - Only files with a `.pdf` extension are processed.
        - If the directory does not exist, a warning is printed and an empty list is returned.
    """
    if folder_path is None:
        folder_path = os.path.join(BASE_DIR, "../resources/")

    all_chunks = []

    if not os.path.exists(folder_path):
        print("No lecture folder found. Using empty context.")
        return []

    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            full_path = os.path.join(folder_path, file)
            print("Processing:", file)
            text = extract_text_from_pdf(full_path)
            chunks = create_chunks(text)
            all_chunks.extend(chunks)

    if len(all_chunks) == 0:
        print("No PDFs found. Using empty context.")

    return all_chunks

def build_index():
    """
    This function:
    1. Loads and processes lecture PDFs into text chunks
    2. Generates embeddings for each chunk using a SentenceTransformer model
    3. Stores both chunks and embeddings in a serialized file

    Returns:
        None

    Side Effects:
        - Writes a file `lecture_embeddings.pkl` to disk.
        - Prints progress and summary information.

    Raises:
        RuntimeError: If embedding generation fails.

    Notes:
        - Uses the `all-MiniLM-L6-v2` model for embeddings.
        - The resulting index is later used for semantic retrieval.
    """
    chunks = process_lecture_folder()

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(chunks)

    data = {"chunks": chunks, "embeddings": embeddings}

    with open(os.path.join(BASE_DIR, "lecture_embeddings.pkl"), "wb") as f:
        pickle.dump(data, f)

    print("Index built with", len(chunks), "chunks")