"""Gemini judge shared by all DeepEval scripts, with rate limiting and retries."""
import os
import time

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from deepeval.models import DeepEvalBaseLLM

load_dotenv()

JUDGE_MODEL = "gemini-3.1-flash-lite"

# Seconds between Gemini calls. Use 12 on the free tier, 2 if billing is on.
MIN_GAP = 12
MAX_RETRIES = 4
RETRY_DELAY_SECONDS = 30

_last_call = 0.0


def wait_turn():
    """Keep a minimum interval between sequential Gemini calls."""
    global _last_call
    remaining = MIN_GAP - (time.monotonic() - _last_call)
    if remaining > 0:
        time.sleep(remaining)
    _last_call = time.monotonic()


def as_text(content) -> str:
    """Convert a LangChain message content into a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
        )
    return str(content)


class GeminiJudge(DeepEvalBaseLLM):
    """DeepEval judge powered by Gemini through LangChain."""

    def __init__(self, model_name=JUDGE_MODEL):
        self.model_name = model_name
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is missing. Check your .env file.")
        self.plain = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0,
            google_api_key=api_key,
            timeout=90,
            max_retries=0,
        )

    def load_model(self):
        return self.plain

    def generate(self, prompt: str, schema=None):
        last_error = None
        for attempt in range(MAX_RETRIES + 1):
            wait_turn()
            try:
                if schema is None:
                    return as_text(self.plain.invoke(prompt).content)
                return self.plain.with_structured_output(schema).invoke(prompt)
            except Exception as exc:
                last_error = exc
                print(
                    f"\nGemini request failed ({attempt + 1}/{MAX_RETRIES + 1}): "
                    f"{str(exc)[:200]}"
                )
                if attempt < MAX_RETRIES:
                    delay = RETRY_DELAY_SECONDS * (attempt + 1)
                    print(f"Retrying in {delay} seconds...")
                    time.sleep(delay)
        raise RuntimeError(
            f"Gemini failed after {MAX_RETRIES + 1} attempts: {last_error}"
        ) from last_error

    async def a_generate(self, prompt: str, schema=None):
        # Evals use async_mode=False, so synchronous generation is intentional.
        return self.generate(prompt, schema)

    def get_model_name(self):
        return self.model_name
