from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model():
    """
    Returns the HuggingFace sentence-transformers embedding model.
    Model: all-MiniLM-L6-v2 (384-dim, fast, good quality).
    """
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return embeddings
