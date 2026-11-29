from functools import lru_cache
from sentence_transformers import CrossEncoder


@lru_cache(maxsize=1)
def get_reranker():
    """
    Returns a cached CrossEncoder reranker model.
    Model: ms-marco-MiniLM-L-6-v2 (fast, accurate passage reranking).
    Cached with lru_cache so the model is only loaded once per process.
    """
    model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return model
