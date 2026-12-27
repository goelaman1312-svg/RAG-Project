"""The one place that creates the two AI models the app uses.

MODEL_PROVIDER=ollama (default): both run on this computer.
MODEL_PROVIDER=gemini: both run on Google's Gemini API (for the online version).
"""
from src.config import (
    MODEL_PROVIDER, OLLAMA_BASE_URL, ANSWER_MODEL, EMBEDDING_MODEL, GEMINI_API_KEY,
)


def make_llm(temperature: float):
    """The model that writes the answers."""
    if MODEL_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=ANSWER_MODEL, temperature=temperature, google_api_key=GEMINI_API_KEY,
            timeout=90, max_retries=2,
        )
    from langchain_ollama import ChatOllama

    return ChatOllama(model=ANSWER_MODEL, base_url=OLLAMA_BASE_URL, temperature=temperature)


def make_embeddings():
    """The model that turns text into numbers, so that it can be searched by meaning."""
    if MODEL_PROVIDER == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=GEMINI_API_KEY)
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
