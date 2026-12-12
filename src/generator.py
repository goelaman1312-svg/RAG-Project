from typing import List, Dict, Any

from langchain_ollama import ChatOllama

from src.config import OLLAMA_BASE_URL, LLM_MODEL

GENERATOR_MODEL = LLM_MODEL
TEMPERATURE = 0.2

llm = ChatOllama(
    model=GENERATOR_MODEL,
    base_url=OLLAMA_BASE_URL,
    temperature=TEMPERATURE,
)


def _label(s: Dict[str, Any]) -> str:
    if s.get("source_type") == "document":
        return f"page {s['page']}" if s.get("page") else "document"
    return f"{s['start_time']}s"


def build_prompt(question: str, sources: List[Dict[str, Any]]) -> str:
    # Video prompts are unchanged, so existing eval baselines stay comparable.
    kind = "document" if sources and sources[0].get("source_type") == "document" else "video"
    context_str = "\n\n".join(f"[{_label(s)}]: {s['text']}" for s in sources)
    return (
        f"Answer the question using ONLY the provided {kind} context below. "
        "If the answer cannot be found in the context, state clearly that it is not discussed.\n\n"
        f"{kind.capitalize()} Context:\n{context_str}\n\nQuestion: {question}"
    )


def generate_answer(question: str, sources: List[Dict[str, Any]]) -> str:
    """Needs only a question and context chunks. The retriever is not involved."""
    response = llm.invoke(build_prompt(question, sources))
    return response.content