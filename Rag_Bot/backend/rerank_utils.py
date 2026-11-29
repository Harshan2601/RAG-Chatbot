from reranker import get_reranker


def rerank_documents(query: str, docs: list) -> list:
    """
    Rerank a list of documents against a query using a CrossEncoder.
    Returns documents sorted from most to least relevant,
    each augmented with a `.metadata['rerank_score']` field.
    """
    if not docs:
        return docs

    reranker = get_reranker()

    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(docs, scores),
        key=lambda x: x[1],
        reverse=True
    )

    # Attach the rerank score into document metadata for downstream use
    ranked_docs = []
    for doc, score in ranked:
        doc.metadata["rerank_score"] = float(score)
        ranked_docs.append(doc)

    return ranked_docs
