from typing import TypedDict


class GraphState(TypedDict):
    """State schema for the LangGraph RAG pipeline."""

    # Original user question
    question: str

    # Rewritten standalone question (after history node)
    rewritten_question: str

    # Conversation history as a list of {"user": ..., "assistant": ...} dicts
    chat_history: list

    # Formatted history string passed to the LLM prompt
    history_text: str

    # The Chroma vector store to retrieve from
    vector_store: object

    # Retrieved (and optionally reranked) documents
    docs: list

    # Final generated answer
    answer: str
