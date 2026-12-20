"""End-to-end pipeline evaluation (retriever + generator) with DeepEval.

For every answerable golden question this runs src.pipeline.run_pipeline and
scores the result with:
  - AnswerRelevancyMetric     : is the answer on-topic for the question?
  - FaithfulnessMetric        : is the answer supported by the retrieved chunks?
  - ContextualRelevancyMetric : are the retrieved chunks relevant to the question?

Run:  python -m eval.eval_pipeline_deepeval
"""
import json
import os
import statistics

from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
)

from src.pipeline import run_pipeline
from src.generator import GENERATOR_MODEL, TEMPERATURE
from eval.judge import GeminiJudge, JUDGE_MODEL

load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================

GOLDEN_PATH = "golden/golden_set.json"
DEFAULT_VIDEO_ID = "Qtl8lJwbd4g"   # golden_set.json has no video_id per item

TOP_K = 4
RETRIEVAL_THRESHOLD = 0.20          # similarity cutoff used by the retriever
THRESHOLD = 0.7                     # DeepEval pass mark

# Start with 1-2 while debugging. None = all answerable questions.
LIMIT = None  

OUTPUT_PATH = "eval/results/pipeline_run1_baseline.json"


# ============================================================
# HELPERS
# ============================================================

def load_items():
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = [d for d in data if d.get("question_type", "answerable") == "answerable"]
    if LIMIT is not None:
        items = items[:LIMIT]
    if not items:
        raise ValueError("No answerable questions found in the golden set.")
    return items


def save_results(rows):
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    output = {
        "config": {
            "generator_model": GENERATOR_MODEL,
            "generator_temperature": TEMPERATURE,
            "judge": JUDGE_MODEL,
            "top_k": TOP_K,
            "retrieval_threshold": RETRIEVAL_THRESHOLD,
            "deepeval_threshold": THRESHOLD,
            "golden_set": GOLDEN_PATH,
            "limit": LIMIT,
        },
        "rows": rows,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


def run_metric(name, metric_class, judge, test_case, row):
    try:
        metric = metric_class(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
        )
        metric.measure(test_case)
        row[name] = float(metric.score) if metric.score is not None else None
        row[name + "_reason"] = metric.reason
        print(f"{name}: {row[name]}")
    except Exception as exc:
        row[name] = None
        row[name + "_reason"] = f"Judge error: {type(exc).__name__}: {exc}"
        print(f"{name} failed: {exc}")


# ============================================================
# EVALUATION
# ============================================================

def run():
    items = load_items()
    print(f"Loaded {len(items)} answerable questions.")
    print(f"Generator: {GENERATOR_MODEL} | Judge: {JUDGE_MODEL} | k={TOP_K}")

    judge = GeminiJudge()
    rows = []

    for index, item in enumerate(items, start=1):
        video_id = item.get("video_id", DEFAULT_VIDEO_ID)
        print(f"\n{'=' * 70}\nQuestion {index}/{len(items)} | {item['id']}")
        print("QUESTION:", item["query"])

        row = {
            "id": item["id"],
            "video_id": video_id,
            "query": item["query"],
            "ideal_answer": item["ideal_answer"],
        }

        # ---- run the real pipeline (retriever -> generator) ----
        try:
            result = run_pipeline(
                video_id, item["query"], k=TOP_K, threshold=RETRIEVAL_THRESHOLD
            )
        except Exception as exc:
            print("Pipeline failed:", exc)
            row["error"] = f"Pipeline error: {exc}"
            rows.append(row)
            save_results(rows)
            continue

        row["generated_answer"] = result["answer"]
        row["retrieved"] = result["sources"]
        row["latency"] = result["latency"]
        print("GENERATED ANSWER:", result["answer"])
        print("IDEAL ANSWER:", item["ideal_answer"])
        print(f"Retrieved {len(result['sources'])} chunk(s) | latency {result['latency']}")

        # ---- score it ----
        if not result["retrieval_context"]:
            # Nothing passed the retrieval threshold: judges need context to work.
            print("No chunks retrieved - scoring all metrics as 0.")
            for name in ("answer_relevancy", "faithfulness", "contextual_relevancy"):
                row[name] = 0.0
                row[name + "_reason"] = "Retriever returned no chunks above the threshold."
            rows.append(row)
            save_results(rows)
            continue

        test_case = LLMTestCase(
            input=item["query"],
            actual_output=result["answer"],
            expected_output=item["ideal_answer"],
            retrieval_context=result["retrieval_context"],
        )
        run_metric("answer_relevancy", AnswerRelevancyMetric, judge, test_case, row)
        run_metric("faithfulness", FaithfulnessMetric, judge, test_case, row)
        run_metric("contextual_relevancy", ContextualRelevancyMetric, judge, test_case, row)

        rows.append(row)
        save_results(rows)

    return rows


def summarize(rows):
    print("\n\n" + "=" * 60)
    print("PIPELINE EVALUATION SUMMARY")
    print("=" * 60)

    for name in ("answer_relevancy", "faithfulness", "contextual_relevancy"):
        scores = [r[name] for r in rows if r.get(name) is not None]
        avg = round(statistics.mean(scores), 3) if scores else None
        print(f"{name}: average={avg}, scored={len(scores)}/{len(rows)}")

    totals = [r["latency"]["total_s"] for r in rows if "latency" in r]
    if totals:
        print(f"average latency: {round(statistics.mean(totals), 1)}s per question")
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    try:
        results = run()
        summarize(results)
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user.")
