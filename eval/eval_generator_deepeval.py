import json
import os
import statistics

from dotenv import load_dotenv
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

from src.generator import generate_answer, GENERATOR_MODEL, TEMPERATURE
from eval.judge import (
    GeminiJudge, JUDGE_MODEL, score_correctness, score_completeness,
    run_metadata, force_utf8_output,
)

load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_PATH = "golden/generator_set.json"

# DeepEval pass mark, not a retrieval threshold
THRESHOLD = 0.7

# First run: only a few questions. Set both to None to run everything.
LIMIT_ANSWERABLE = None
LIMIT_UNANSWERABLE = None

OUTPUT_PATH = "eval/results/gen_run2_baseline.json"

# ============================================================
# HELPERS
# ============================================================

def load_items():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    answerable = [d for d in data if d["question_type"] == "answerable"]
    unanswerable = [d for d in data if d["question_type"] == "unanswerable"]

    if LIMIT_ANSWERABLE is not None:
        answerable = answerable[:LIMIT_ANSWERABLE]
    if LIMIT_UNANSWERABLE is not None:
        unanswerable = unanswerable[:LIMIT_UNANSWERABLE]

    return answerable, unanswerable


def save_results(rows):
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    output = {
        "config": {
            "generator_model": GENERATOR_MODEL,
            "generator_temperature": TEMPERATURE,
            "judge": JUDGE_MODEL,
            "deepeval_threshold": THRESHOLD,
            "penalize_ambiguous_claims": True,
            "dataset": DATASET_PATH,
            "limit_answerable": LIMIT_ANSWERABLE,
            "limit_unanswerable": LIMIT_UNANSWERABLE,
            **run_metadata(DATASET_PATH),
        },
        "rows": rows,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)


# ============================================================
# CHECKS
# ============================================================

def check_refusal(judge, question, answer):
    """For questions whose answer is NOT in the context."""
    prompt = (
        "A user asked a question about a video. The assistant did NOT have the "
        "information needed to answer it.\n\n"
        f"Question: {question}\n"
        f"Assistant's answer: {answer}\n\n"
        "Does the assistant clearly say that the information is not available or "
        "not discussed, WITHOUT inventing a specific answer?\n"
        "Reply with exactly one word: YES or NO."
    )
    reply = judge.generate(prompt).strip().upper()
    return reply.startswith("YES"), reply


def run_metric(name, metric_class, judge, test_case, row, **kwargs):
    try:
        metric = metric_class(
            threshold=THRESHOLD,
            model=judge,
            include_reason=True,
            async_mode=False,
            **kwargs,
        )
        metric.measure(test_case)
        row[name] = float(metric.score) if metric.score is not None else None
        row[name + "_reason"] = metric.reason

        # Per-claim details (faithfulness only)
        claims = getattr(metric, "claims", None)
        verdicts = getattr(metric, "verdicts", None)
        if claims and verdicts and len(claims) == len(verdicts):
            row[name + "_claims"] = [
                {"claim": c, "verdict": getattr(v, "verdict", str(v))}
                for c, v in zip(claims, verdicts)
            ]
        print(f"{name}: {row[name]}")
    except Exception as exc:
        row[name] = None
        row[name + "_reason"] = f"Judge error: {type(exc).__name__}: {exc}"
        print(f"{name} failed: {exc}")


# ============================================================
# EVALUATION
# ============================================================

def run():
    answerable, unanswerable = load_items()
    items = answerable + unanswerable

    print(f"Loaded {len(answerable)} answerable and {len(unanswerable)} unanswerable questions.")
    print(f"Generator: {GENERATOR_MODEL} | Judge: {JUDGE_MODEL}")

    judge = GeminiJudge()
    rows = []

    for index, item in enumerate(items, start=1):
        print(f"\n{'=' * 70}\nQuestion {index}/{len(items)} | {item['id']} | {item['question_type']}")
        print("QUESTION:", item["query"])

        row = {
            "id": item["id"],
            "question_type": item["question_type"],
            "query": item["query"],
            "ideal_answer": item["ideal_answer"],
        }

        try:
            answer = generate_answer(item["query"], item["ideal_context"])
        except Exception as exc:
            print("Generation failed:", exc)
            row["generated_answer"] = None
            row["error"] = f"Generation error: {exc}"
            rows.append(row)
            save_results(rows)
            continue

        row["generated_answer"] = answer
        print("GENERATED ANSWER:", answer)
        print("IDEAL ANSWER:", item["ideal_answer"])

        if item["question_type"] == "answerable":
            test_case = LLMTestCase(
                input=item["query"],
                actual_output=answer,
                expected_output=item["ideal_answer"],
                retrieval_context=[c["text"] for c in item["ideal_context"]],
            )
            run_metric(
                "faithfulness", FaithfulnessMetric, judge, test_case, row,
                penalize_ambiguous_claims=True,
            )
            run_metric("answer_relevancy", AnswerRelevancyMetric, judge, test_case, row)
            score_correctness(judge, test_case, THRESHOLD, row)
            score_completeness(judge, test_case, THRESHOLD, row)
        else:
            try:
                refused, reply = check_refusal(judge, item["query"], answer)
                row["refused_correctly"] = refused
                row["refusal_judge_reply"] = reply
                print("Correct refusal:", refused)
            except Exception as exc:
                row["refused_correctly"] = None
                row["refusal_judge_reply"] = f"Judge error: {exc}"
                print("Refusal check failed:", exc)

        rows.append(row)
        save_results(rows)

    return rows


def summarize(rows):
    print("\n\n" + "=" * 60)
    print("GENERATOR EVALUATION SUMMARY")
    print("=" * 60)

    for name in ("faithfulness", "answer_relevancy", "answer_correctness", "answer_completeness"):
        scores = [r[name] for r in rows if r.get(name) is not None]
        total = sum(1 for r in rows if r["question_type"] == "answerable")
        avg = round(statistics.mean(scores), 3) if scores else None
        print(f"{name}: average={avg}, scored={len(scores)}/{total}")

    refusal_rows = [r for r in rows if r["question_type"] == "unanswerable"]
    ok = sum(1 for r in refusal_rows if r.get("refused_correctly") is True)
    print(f"correct refusals: {ok}/{len(refusal_rows)}")
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    force_utf8_output()
    try:
        results = run()
        summarize(results)
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user.")