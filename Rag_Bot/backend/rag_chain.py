from langchain_core.messages import HumanMessage

from retriever import get_retriever
from prompt_builder import get_prompt
from llm import get_llm
from rerank_utils import rerank_documents


def ask_question(vector_store, question):

    # Retrieve

    retriever = get_retriever(
        vector_store
    )

    docs = retriever.invoke(
        question
    )

    # Rerank

    docs = rerank_documents(
        question,
        docs
    )

    # Top 3

    docs = docs[:3]

    # Build Context

    context = "\n\n".join(
        [
            doc.page_content
            for doc in docs
        ]
    )

    # Prompt

    prompt = get_prompt()

    final_prompt = prompt.format(
        chat_history="",
        context=context,
        question=question
    )

    # LLM

    llm = get_llm()

    print(
        "\n===== CONTEXT SENT TO LLM =====\n"
    )

    print(
        context[:2000]
    )

    response = llm.invoke(
        [HumanMessage(content=final_prompt)]
    )

    return (
        response.content,
        docs
    )