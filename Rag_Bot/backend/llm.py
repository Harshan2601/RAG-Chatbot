import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()


def get_llm():
    """
    Returns a ChatOllama LLM instance.
    - If OLLAMA_API_KEY is set in .env → connects to Ollama Cloud (remote).
    - Otherwise → connects to local Ollama instance.
    """
    api_key = os.getenv("OLLAMA_API_KEY")

    if api_key:
        llm = ChatOllama(
            model="gemma4:31b",
            base_url="https://ollama.com",
            temperature=0,
            client_kwargs={
                "headers": {
                    "Authorization": f"Bearer {api_key}"
                }
            }
        )
    else:
        llm = ChatOllama(
            model="gemma4:31b",
            temperature=0
        )

    return llm
