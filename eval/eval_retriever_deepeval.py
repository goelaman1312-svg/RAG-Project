import json
import os
import statistics

from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    ContextualRecallMetric,
    ContextualPrecisionMetric,
)

from src.retriever import retrieve, is_ingested
from eval.judge import GeminiJudge, JUDGE_MODEL, MIN_GAP


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

GOLDEN_PATH = "golden/golden_set.json"
DEFAULT_VIDEO_ID = "Qtl8lJwbd4g"

# DeepEval metric pass threshold, not retriever similarity threshold
THRESHOLD = 0.7

TOP_K = 4

# Start with 1 or 2 questions while debugging.
# Set to None to evaluate every answerable question.
LIMIT = None

OUTPUT_PATH = "eval/results/run7_k4_win60.json"

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_answerable():
    """Load answerable questions from the existing golden dataset."""
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(
            f"{GOLDEN_PATH} must contain a JSON list of questions."
        )

    items = [
        item
        for item in data
        if item.get("question_type", "answerable") == "answerable"
    ]

    if LIMIT is not None:
        items = items[:LIMIT]

    if not items:
        raise ValueError(
            "No answerable questions found. Check question_type "
            "in your golden dataset."
        )

    return items


def save_results(rows):
    """Save progress after every question to avoid losing results."""
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    output = {
        "config": {
            "top_k": TOP_K,
            "judge": JUDGE_MODEL,
            "deepeval_threshold": THRESHOLD,
            "golden_set": GOLDEN_PATH,
            "limit": LIMIT,
            "min_gap_seconds": MIN_GAP,
            "chunk_window_sec": 60, 
            "chunk_overlap_sec": 15, 
            "embedding_model": "nomic-embed-text", 
            "retrieval_threshold": -100.0, 
            "text_cleaning": True,  
        },
        "rows": rows,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


def print_sources(question, expected_answer, sources):
    """Inspect retrieval results before spending calls on the judge."""
    print("\n" + "=" * 75)
    print("QUESTION:", question)
    print("EXPECTED ANSWER:", expected_answer)
    print("CHUNKS RETURNED:", len(sources))

    for index, source in enumerate(sources, start=1):
        print(f"\n--- Retrieved chunk {index} ---")
        print("Chunk ID:", source.get("chunk_id"))
        print("Score:", source.get("score"))
        print("Timestamp:", source.get("start_time"))
        print("Text:", source.get("text", "")[:800])


# ============================================================
# EVALUATION
# ============================================================

def run():
    questions = load_answerable()

    print(f"Loaded {len(questions)} answerable questions.")
    print(f"Judge: {JUDGE_MODEL}")
    print(f"Top K: {TOP_K}")
    print(f"Output: {OUTPUT_PATH}")

    judge = GeminiJudge()
    rows = []

    for index, item in enumerate(questions, start=1):
        question_id = item.get("id", f"question_{index}")
        video_id = item.get("video_id", DEFAULT_VIDEO_ID)

        print(
            f"\n\nQuestion {index}/{len(questions)} "
            f"| ID: {question_id}"
        )

        try:
            if not is_ingested(video_id):
                raise RuntimeError(
                    f"Video {video_id} is not ingested. "
                    "Run your ingestion pipeline first."
                )

            # Keep the existing retriever interface.
            # This disables filtering only if retrieve() applies
            # its threshold to the returned relevance scores.
            sources = retrieve(
                video_id,
                item["query"],
                k=TOP_K,
                threshold=-100.0,
            )

        except Exception as exc:
            print("Retrieval failed:", str(exc))

            rows.append({
                "id": question_id,
                "query": item.get("query"),
                "retrieved_count": 0,
                "recall": None,
                "recall_reason": f"Retrieval error: {exc}",
                "precision": None,
                "precision_reason": f"Retrieval error: {exc}",
            })

            save_results(rows)
            continue

        print_sources(
            item["query"],
            item["ideal_answer"],
            sources,
        )

        row = {
            "id": question_id,
            "query": item["query"],
            "expected_answer": item["ideal_answer"],
            "source": item.get("source"),
            "timeline": item.get("timeline"),
            "retrieved_count": len(sources),
            "retrieved_chunks": [
                {
                    "chunk_id": source.get("chunk_id"),
                    "start_time": source.get("start_time"),
                    "score": source.get("score"),
                    "text": source.get("text", ""),
                    "url": source.get("url"),
                }
                for source in sources
            ],
            "recall": None,
            "recall_reason": None,
            "precision": None,
            "precision_reason": None,
        }

        # Without retrieved context, don't spend judge calls
        # evaluating an empty context.
        if not sources:
            reason = (
                "No chunks were returned by the retriever; "
                "LLM metrics were skipped."
            )
            row["recall_reason"] = reason
            row["precision_reason"] = reason

            rows.append(row)
            save_results(rows)

            print("No chunks returned. Skipping judge calls.")
            continue

        test_case = LLMTestCase(
            input=item["query"],
            expected_output=item["ideal_answer"],
            actual_output=(
                "Generator not evaluated in this run."
            ),
            retrieval_context=[
                source["text"] for source in sources
            ],
        )

        metrics = [
            ("recall", ContextualRecallMetric),
            ("precision", ContextualPrecisionMetric),
        ]

        for metric_name, metric_class in metrics:
            try:
                metric = metric_class(
                    threshold=THRESHOLD,
                    model=judge,
                    include_reason=True,
                    async_mode=False,
                )

                metric.measure(test_case)

                score = metric.score
                row[metric_name] = (
                    float(score) if score is not None else None
                )
                row[f"{metric_name}_reason"] = metric.reason

                print(
                    f"{metric_name}: {row[metric_name]}"
                )
                print(
                    f"Reason: {row[f'{metric_name}_reason']}"
                )

            except Exception as exc:
                row[metric_name] = None
                row[f"{metric_name}_reason"] = (
                    f"Judge error: {type(exc).__name__}: {exc}"
                )

                print(
                    f"{metric_name} evaluation failed: {exc}"
                )

        rows.append(row)

        # Save after each question so a later failure
        # does not discard earlier results.
        save_results(rows)

    return rows


# ============================================================
# SUMMARY
# ============================================================

def summarize(rows):
    print("\n\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    for metric_name in ("recall", "precision"):
        scores = [
            row[metric_name]
            for row in rows
            if row.get(metric_name) is not None
        ]

        failures = len(rows) - len(scores)

        average = (
            round(statistics.mean(scores), 3)
            if scores
            else None
        )

        print(
            f"{metric_name}: average={average}, "
            f"successful={len(scores)}, "
            f"missing_or_failed={failures}"
        )

    print(f"\nResults saved to: {OUTPUT_PATH}")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    try:
        results = run()
        summarize(results)

    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user.")

    except Exception as exc:
        print(f"\nEvaluation stopped: {type(exc).__name__}: {exc}")
        raise
