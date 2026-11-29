from langchain_core.messages import HumanMessage
from retriever import get_retriever
from rerank_utils import rerank_documents
from prompt_builder import get_prompt
from llm import get_llm
from Documents_Store import get_vector_store


# ---------------------------------------------------------------------------
# History Node
# ---------------------------------------------------------------------------

def history_node(state: dict) -> dict:
    """
    Formats the chat history list into a readable string
    for injection into the prompt.
    """
    history = state.get("chat_history", [])
    history_text = ""

    for msg in history:
        history_text += f"User: {msg['user']}\n"
        history_text += f"Assistant: {msg['assistant']}\n\n"

    return {"history_text": history_text}


# ---------------------------------------------------------------------------
# Rewrite Node
# ---------------------------------------------------------------------------

def rewrite_node(state: dict) -> dict:
    """
    Uses the LLM to rewrite the latest question into a self-contained
    standalone question, resolving pronouns from chat history.
    """
    question = state["question"]
    history_text = state.get("history_text", "")

    llm = get_llm()

    rewrite_prompt = f"""
Given the conversation history and the latest question,
rewrite the latest question into a standalone question.

Conversation History:
{history_text}

Latest Question:
{question}

Rules:
- Preserve the original meaning.
- Replace pronouns like it, they, that, this with actual entities.
- Return ONLY the rewritten question, nothing else.
- Do not explain or add any commentary.

Standalone Question:
"""

    response = llm.invoke([HumanMessage(content=rewrite_prompt)])
    rewritten_question = response.content.strip()

    print(f"\n===== REWRITTEN QUESTION =====\n{rewritten_question}")

    return {"rewritten_question": rewritten_question}


# ---------------------------------------------------------------------------
# Retrieve Node
# ---------------------------------------------------------------------------

def retrieve_node(state: dict) -> dict:
    """
    Retrieves the top-k most relevant document chunks from the vector store
    using MMR retrieval on the rewritten question.
    """
    vector_store = state["vector_store"]
    question = state.get("rewritten_question", state["question"])

    retriever = get_retriever(vector_store))
    docs = retriever.invoke(question)

    return {"docs": docs}


# ---------------------------------------------------------------------------
# Rerank Node
# ---------------------------------------------------------------------------

def rerank_node(state: dict) -> dict:
    """
    Reranks retrieved documents using a CrossEncoder and keeps the top 5.
    Document metadata will include 'rerank_score' after this step.
    """
    question = state.get("rewritten_question", state["question"])
    docs = state["docs"]

    reranked_docs = rerank_documents(question, docs)
    reranked_docs = reranked_docs[:5]  # keep top 5 after reranking

    return {"docs": reranked_docs}


# ---------------------------------------------------------------------------
# Generate Node
# ---------------------------------------------------------------------------

def generate_node(state: dict) -> dict:
    """
    Generates the final answer using the LLM, context from retrieved docs,
    and the formatted chat history.
    """
    question = state["question"]
    docs = state["docs"]
    history_text = state.get("history_text", "")

    # Build a numbered context block so citations are traceable
    context = "\n\n".join(
        f"--- Source {i} ---\n{doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )

    prompt = get_prompt()
    final_prompt = prompt.format(
        chat_history=history_text,
        context=context,
        question=question,
    )

    llm = get_llm()
    response = llm.invoke([HumanMessage(content=final_prompt)])

    return {"answer": response.content}
