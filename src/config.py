import os
from dotenv import load_dotenv

load_dotenv(override=True)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")

# Where the models run: "ollama" (this computer, the default) or "gemini" (Google's API).
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "ollama").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
if MODEL_PROVIDER not in ("ollama", "gemini"):
    raise ValueError(f"MODEL_PROVIDER must be 'ollama' or 'gemini', not {MODEL_PROVIDER!r}")
if MODEL_PROVIDER == "gemini" and not GEMINI_API_KEY:
    raise ValueError("MODEL_PROVIDER=gemini needs GEMINI_API_KEY. Add it to your .env file.")

if MODEL_PROVIDER == "gemini":
    ANSWER_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-3.1-flash-lite")
    EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
else:
    ANSWER_MODEL = LLM_MODEL
    EMBEDDING_MODEL = "nomic-embed-text"
CHUNK_WINDOW_SEC = int(os.getenv("CHUNK_WINDOW_SEC", "30"))
CHUNK_OVERLAP_SEC = int(os.getenv("CHUNK_OVERLAP_SEC", "10"))

# How the retriever searches: "vector" (meaning search, the original behaviour),
# "hybrid" (meaning + keyword search) or "hybrid_rerank" (hybrid + reranker).
# Defaults below were chosen by the Step 5 tuning (eval/results/tuning_step5.json).
RETRIEVAL_MODE = os.getenv("RETRIEVAL_MODE", "hybrid_rerank")
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))                    # chunks given to the answer model
# Minimum meaning-similarity score. Each embedding model has its own scale: with Gemini,
# off-topic questions scored up to 0.62 and answerable ones from 0.735 on the golden set.
_DEFAULT_THRESHOLD = "0.68" if MODEL_PROVIDER == "gemini" else "0.50"
RETRIEVAL_THRESHOLD = float(os.getenv("RETRIEVAL_THRESHOLD", _DEFAULT_THRESHOLD))

# Reranker (used by the "hybrid_rerank" mode): a small model that re-scores the
# candidate chunks against the question. Downloaded once from Hugging Face.
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "8"))
