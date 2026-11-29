def get_retriever(vector_store, k: int = 10, fetch_k: int = 30):
    """
    Returns an MMR retriever from the given vector store.
    MMR balances relevance and diversity, reducing redundancy.
    """
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": fetch_k,
        }
    )
    return retriever
