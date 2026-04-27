import pickle
import os
from sentence_transformers import SentenceTransformer, util

MODEL_NAME = "all-MiniLM-L6-v2"

BASE_DIR = os.path.dirname(__file__)
SENTENCE_EMBEDDINGS_FILE = os.path.join(BASE_DIR, "sentence_embeddings.pkl")

_model = None
_chunks = None
_embeddings = None


def _load_index():
    global _model, _chunks, _embeddings

    if _chunks is not None:
        return  # already loaded

    if not os.path.exists(SENTENCE_EMBEDDINGS_FILE):
        raise FileNotFoundError(
            f"Sentence index not found at '{SENTENCE_EMBEDDINGS_FILE}'. "
            "Run build_sentence_index() from ingestion_sentence.py first."
        )

    with open(SENTENCE_EMBEDDINGS_FILE, "rb") as f:
        data = pickle.load(f)

    _chunks = data["chunks"]
    _embeddings = data["embeddings"]
    _model = SentenceTransformer(MODEL_NAME)

    chunk_size = data.get("chunk_size", "?")
    overlap = data.get("overlap", "?")
    print(
        f"[sentence retrieval] Loaded {len(_chunks)} chunks "
        f"(chunk_size={chunk_size}, overlap={overlap})"
    )


def retrieve_context_sentence(question: str, k: int = 3) -> str:
    """
    Embed the question and return the top-k most similar sentence chunks
    as a single newline-separated string.
    """
    _load_index()

    question_embedding = _model.encode(question)
    scores = util.cos_sim(question_embedding, _embeddings)[0]
    top_indices = scores.argsort(descending=True)[:k]
    results = [_chunks[i] for i in top_indices]

    return "\n\n".join(results)