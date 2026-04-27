import os
import json
import pickle
import pdfplumber
import nltk
import numpy as np
from itertools import product
from sentence_transformers import SentenceTransformer, util

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

MODEL_NAME = "all-MiniLM-L6-v2"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SENTENCE_EMBEDDINGS_FILE = os.path.join(BASE_DIR, "sentence_embeddings.pkl")
TUNED_PARAMS_FILE = os.path.join(BASE_DIR, "sentence_best_params.json")

# --- Hyperparameter search space ---
CHUNK_SIZE_OPTIONS = [3, 5, 8, 10]   # number of sentences per chunk
OVERLAP_OPTIONS    = [0, 1, 2, 3]    # number of overlapping sentences between chunks


def extract_text_from_pdf(path: str) -> str:
    """
    Extract textual content from a PDF file.

    Iterates through all pages of the PDF and concatenates extracted text
    into a single string.

    Args:
        path (str): Path to the PDF file.

    Returns:
        str: Combined text from all pages. Returns an empty string if no
        extractable text is found.

    Raises:
        FileNotFoundError: If the file does not exist.
        pdfplumber.PDFSyntaxError: If the PDF is malformed or unreadable.

    Notes:
        - Non-text elements (e.g., images, diagrams) are ignored.
        - Pages without extractable text are skipped.
    """
    
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    return text


def extract_sentences(text: str) -> list[str]:
    """
    Split raw text into clean, filtered sentences.

    Uses NLTKs sentence tokenizer to segment text, then applies basic
    filtering to remove very short or noisy sentences.

    Args:
        text (str): Raw input text.

    Returns:
        List[str]: A list of cleaned sentences.

    Notes:
        - Sentences shorter than 10 characters are discarded.
        - Leading and trailing whitespace is removed.
        - Requires NLTK 'punkt' tokenizer to be downloaded.
    """
    sentences = nltk.sent_tokenize(text)
    return [s.strip() for s in sentences if len(s.strip()) > 10]


def build_sentence_chunks(sentences: list[str], chunk_size: int, overlap: int) -> list[str]:
    """
    Construct overlapping sentence-based chunks using a sliding window
    This function groups consecutive sentences into chunks of fixed size,
    allowing overlap between adjacent chunks to preserve context.

    Args:
        sentences (List[str]): List of input sentences.
        chunk_size (int): Number of sentences per chunk.
        overlap (int): Number of overlapping sentences between consecutive chunks.

    Returns:
        List[str]: A list of sentence chunks (each chunk is a single string).

    Notes:
        - Step size is computed as (chunk_size - overlap).
        - If overlap >= chunk_size, behavior is adjusted to ensure progress.
        - Overlapping improves retrieval quality at the cost of redundancy.
    """
    if not sentences:
        return []

    step = max(1, chunk_size - overlap)
    chunks = []

    for i in range(0, len(sentences), step):
        window = sentences[i : i + chunk_size]
        if window:
            chunks.append(" ".join(window))

    return chunks


def load_all_sentences(folder_path: str = None) -> list[str]:
    """
    Load and tokenize sentences from all PDF files in a directory.

    This function:
    1. Scans a directory for PDF files
    2. Extracts text from each file
    3. Splits text into sentences
    4. Aggregates all sentences into a single list

    Args:
        folder_path (str, optional): Directory containing PDF files.
            Defaults to "../lectures/" relative to the current file.

    Returns:
        List[str]: A list of all extracted sentences. Returns an empty list
        if no valid PDFs are found.

    Notes:
        - Only `.pdf` files are processed.
        - Prints progress for each processed file.
        - Returns empty list if directory is missing or contains no valid content.
    """
    if folder_path is None:
        folder_path = os.path.join(BASE_DIR, "../resources/")

    all_sentences = []

    if not os.path.exists(folder_path):
        print("No lecture folder found. Using empty context.")
        return []

    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            full_path = os.path.join(folder_path, file)
            print(f"Processing: {file}")
            text = extract_text_from_pdf(full_path)
            sentences = extract_sentences(text)
            all_sentences.extend(sentences)

    if not all_sentences:
        print("No PDFs found. Using empty context.")

    return all_sentences


# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------
def _sample_queries(sentences: list[str], n: int = 20) -> list[str]:
    
    if not sentences:
        return []
    step = max(1, len(sentences) // n)
    return sentences[::step][:n]


def _score_params(
    sentences: list[str],
    chunk_size: int,
    overlap: int,
    model: SentenceTransformer,
    query_embeddings: np.ndarray,
    k: int = 3,
) -> float:
    chunks = build_sentence_chunks(sentences, chunk_size, overlap)
    if not chunks:
        return 0.0

    chunk_embeddings = model.encode(chunks, show_progress_bar=False)
    scores = util.cos_sim(query_embeddings, chunk_embeddings)
    top_k_scores = scores.topk(min(k, scores.shape[1]), dim=1).values
    return float(top_k_scores.mean())

def tune_hyperparameters(
    sentences: list[str],
    force_retune: bool = False,
) -> tuple[int, int]:
    if not force_retune and os.path.exists(TUNED_PARAMS_FILE):
        with open(TUNED_PARAMS_FILE) as f:
            params = json.load(f)
        print(
            f"Loaded saved params — chunk_size={params['chunk_size']}, "
            f"overlap={params['overlap']} (score={params['score']:.4f})"
        )
        return params["chunk_size"], params["overlap"]

    print("Tuning hyperparameters ...")
    model = SentenceTransformer(MODEL_NAME)
    queries = _sample_queries(sentences)

    if not queries:
        print("Not enough data to tune; using defaults (chunk_size=5, overlap=1).")
        return 5, 1

    query_embeddings = model.encode(queries, show_progress_bar=False)

    best_score = -1.0
    best_chunk_size = CHUNK_SIZE_OPTIONS[0]
    best_overlap = OVERLAP_OPTIONS[0]

    for chunk_size, overlap in product(CHUNK_SIZE_OPTIONS, OVERLAP_OPTIONS):
        if overlap >= chunk_size:
            continue

        score = _score_params(sentences, chunk_size, overlap, model, query_embeddings)
        print(f"  chunk_size={chunk_size:2d}, overlap={overlap} -> score={score:.4f}")

        if score > best_score:
            best_score = score
            best_chunk_size = chunk_size
            best_overlap = overlap

    print(
        f"\nBest params: chunk_size={best_chunk_size}, overlap={best_overlap} "
        f"(score={best_score:.4f})"
    )

    with open(TUNED_PARAMS_FILE, "w") as f:
        json.dump(
            {"chunk_size": best_chunk_size, "overlap": best_overlap, "score": best_score}, f, indent=2
        )

    return best_chunk_size, best_overlap


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

def build_sentence_index(force_retune: bool = False):
    """
    This function:
    1. Loads and tokenizes lecture PDFs into sentences
    2. Tunes chunking hyperparameters (or loads cached values)
    3. Constructs overlapping sentence chunks
    4. Generates embeddings for each chunk
    5. Saves the index to disk

    Args:
        force_retune (bool, optional): If True, forces re-tuning of
            chunking parameters. Defaults to False.

    Returns:
        None

    Side Effects:
        - Writes embeddings and metadata to `sentence_embeddings.pkl`
        - Writes tuning results to `sentence_best_params.json`
        - Prints progress and summary information

    Notes:
        - Uses `all-MiniLM-L6-v2` for embeddings.
        - Stores chunking configuration alongside embeddings for reproducibility.
        - This index is intended for semantic retrieval tasks.
    """
    sentences = load_all_sentences()

    chunk_size, overlap = tune_hyperparameters(sentences, force_retune=force_retune)

    chunks = build_sentence_chunks(sentences, chunk_size, overlap)
    print(f"Built {len(chunks)} sentence chunks (chunk_size={chunk_size}, overlap={overlap})")

    model = SentenceTransformer(MODEL_NAME)
    embeddings = model.encode(chunks, show_progress_bar=True)

    data = {
        "chunks": chunks,
        "embeddings": embeddings,
        "chunk_size": chunk_size,
        "overlap": overlap,
    }

    with open(SENTENCE_EMBEDDINGS_FILE, "wb") as f:
        pickle.dump(data, f)

    print(f"Sentence index saved to '{SENTENCE_EMBEDDINGS_FILE}'")