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


# ----------------------------------------------------------------------
# Answer correctness (GEval): is the answer factually right vs the ideal?
# ----------------------------------------------------------------------
CORRECTNESS_STEPS = [
    "Read the expected output and list its key facts: names, numbers, "
    "causes, and relationships.",
    "Check whether the actual output states each key fact from the expected "
    "output, allowing different wording.",
    "Penalize any statement in the actual output that contradicts the "
    "expected output or states a different fact.",
    "Do not penalize extra detail that does not contradict the expected "
    "output, and do not penalize style or length.",
    "Give a high score only if the actual output contains all the key facts "
    "without contradiction; give a low score if key facts are missing or wrong.",
]


def score_correctness(judge, test_case, threshold, row):
    """Add 'answer_correctness' and its reason to `row` using a DeepEval GEval metric.

    Needs test_case.input, actual_output and expected_output.
    """
    from deepeval.metrics import GEval
    from deepeval.test_case import SingleTurnParams

    try:
        metric = GEval(
            name="Answer Correctness",
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            evaluation_steps=CORRECTNESS_STEPS,
            model=judge,
            threshold=threshold,
            async_mode=False,
        )
        metric.measure(test_case)
        row["answer_correctness"] = float(metric.score) if metric.score is not None else None
        row["answer_correctness_reason"] = metric.reason
        print(f"answer_correctness: {row['answer_correctness']}")
    except Exception as exc:
        row["answer_correctness"] = None
        row["answer_correctness_reason"] = f"Judge error: {type(exc).__name__}: {exc}"
        print(f"answer_correctness failed: {exc}")


# ----------------------------------------------------------------------
# Run metadata: so every saved result says exactly what produced it
# ----------------------------------------------------------------------
def run_metadata(golden_path):
    """Date, git commit (and whether the tree had uncommitted changes) and a
    short hash of the golden file, to store in every result file."""
    import datetime
    import hashlib
    import subprocess

    def git(*args):
        try:
            return subprocess.run(
                ["git", *args], capture_output=True, text=True, timeout=10
            ).stdout.strip()
        except Exception:
            return ""

    with open(golden_path, "rb") as f:
        golden_hash = hashlib.sha256(f.read()).hexdigest()[:10]
    return {
        "run_date": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "--short", "HEAD") or None,
        "git_dirty": bool(git("status", "--porcelain")),
        "golden_hash": golden_hash,
    }
