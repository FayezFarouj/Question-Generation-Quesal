import pickle
import os
from sentence_transformers import SentenceTransformer, util

MODEL_NAME = "all-MiniLM-L6-v2"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EMBEDDINGS_FILE = os.path.join(BASE_DIR, "lecture_embeddings.pkl")

_model = None
_chunks = None
_embeddings = None


def _load_index():
    """
    Load the precomputed embedding index into memory.
    This function initializes global variables for:
    - Text chunks
    - Corresponding embeddings
    - Embedding model

    It ensures the index is loaded only once (lazy loading).

    Returns:
        None

    Raises:
        FileNotFoundError: If the embeddings file does not exist.

    Notes:
        - Uses global state to cache the index after first load.
        - Should not be called directly; used internally by retrieval functions.
    """
    global _model, _chunks, _embeddings

    if _chunks is not None:
        return  # already loaded

    if not os.path.exists(EMBEDDINGS_FILE):
        raise FileNotFoundError(
            f"Index not found at '{EMBEDDINGS_FILE}'. "
            "Run build_index() from ingestion.py first."
        )

    with open(EMBEDDINGS_FILE, "rb") as f:
        data = pickle.load(f)

    _chunks = data["chunks"]
    _embeddings = data["embeddings"]
    _model = SentenceTransformer(MODEL_NAME)
    print(f"[fixed retrieval] Loaded {len(_chunks)} chunks")


def retrieve_context(question, k=3):
    """
    Retrieve the top-k most relevant text chunks for a given question.

    This function computes the semantic similarity between the input question
    and precomputed text embeddings, returning the most relevant chunks.

    Args:
        question (str): The query question.
        k (int, optional): Number of top relevant chunks to retrieve.
            Defaults to 3.

    Returns:
        str: A single string containing the top-k chunks separated by double newlines.

    Raises:
        RuntimeError: If the embedding model fails during encoding.

    Notes:
        - Uses cosine similarity for ranking relevance.
        - Requires the embedding index to be built beforehand.
        - Calls `_load_index()` internally if needed.
    """
    _load_index()

    question_embedding = _model.encode(question)
    scores = util.cos_sim(question_embedding, _embeddings)[0]
    top_indices = scores.argsort(descending=True)[:k]
    results = [_chunks[i] for i in top_indices]

    return "\n\n".join(results)