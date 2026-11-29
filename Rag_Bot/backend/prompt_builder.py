from langchain_core.prompts import PromptTemplate


def get_prompt() -> PromptTemplate:
    """
    Returns a PromptTemplate for RAG answer generation.
    - Uses chat history for pronoun resolution.
    - Requires inline [Source X] citations.
    - Instructs the model to say "I don't know" when answer is not in context.
    """
    template = """
You are a helpful AI Technical Support assistant.

Use the chat history and document context to answer the question.

Chat History:
{chat_history}

Context:
{context}

Question:
{question}

Instructions:
- Use chat history to resolve references such as "it", "they", "that", "this".
- Use ONLY the document context for factual answers.
- Whenever you make a factual claim, cite the relevant source inline using [Source X].
- If the answer is not found in the context, say:
  "I don't know based on the provided documents."
- Be concise and clear.

Answer:
"""

    return PromptTemplate(
        input_variables=["chat_history", "context", "question"],
        template=template,
    )
