"""End-to-end pipeline evaluation (retriever + generator) with DeepEval.

Runs every golden question through src.pipeline.run_pipeline and scores it
according to its question_type:

  answerable            -> AnswerRelevancy, Faithfulness, ContextualRelevancy,
                           AnswerCorrectness and AnswerCompleteness (GEval vs the ideal answer)
  unanswerable          -> pass only if the system refuses (says "not discussed")
  out_of_scope          -> same refusal check
  ambiguous             -> REPORT ONLY: did the answer ask for clarification?
                           (not part of the headline scores)

Run (from the project root):
  python -m eval.eval_pipeline_deepeval --source CqOfi41LfDw
  python -m eval.eval_pipeline_deepeval --source doc_bdfaa68d8984
  python -m eval.eval_pipeline_deepeval --source Qtl8lJwbd4g
  python -m eval.eval_pipeline_deepeval --source CqOfi41LfDw --limit 2   # smoke test
  python -m eval.eval_pipeline_deepeval --source doc_bdfaa68d8984 --resume  # continue an interrupted run

Each source writes its own file: eval/results/pipeline_v2_<source>.json

RUN HISTORY (hybrid_rerank, cutoff 0.5, all three sources, 56 questions)
                          before safety rules    after safety rules
                          (22-23 Dec 2026)       (25-26 Dec 2026)
  answer relevancy             0.95                   0.96
  faithfulness                 0.93                   0.86
  contextual relevancy         0.47                   0.47
  answer correctness           0.83                   0.82
  answer completeness          0.86                   0.84
  refused unanswerable         10/10                  7/10
  refused out of scope         4/4                    2/4
  asked for clarification      0/7                    0/7
The new refusal misses are replies like "I cannot share that" instead of
"not discussed". The newer results are in the *_after_safety.json files.
Refusal wording then fixed (27 Dec 2026), only some questions re-tested
(eval/results/targeted_prompt_fix.json): refused unanswerable 10/10, out of
scope 4/4; 5 weaker answers improved on faithfulness (0.55 -> 0.62) and
correctness (0.50 -> 0.60) but are still below the first run (1.00, 0.68).
The full 56 questions have NOT been re-run with the fixed prompt.

GEMINI SETUP (MODEL_PROVIDER=gemini, cutoff 0.68, 27 Dec 2026), a sample only:
12 answerable questions: faithfulness 0.97, correctness 0.94, completeness 0.93
(Ollama on the same 12: 0.92, 0.85, 0.88). Refused 14/14. The judge is the same
Gemini model that wrote the answers, so these are probably optimistic.
Saved in eval/results/quality_sample_gemini.json.

GEMINI SETUP (MODEL_PROVIDER=gemini, cutoff 0.68, 27 Dec 2026), a sample only:
12 answerable questions: faithfulness 0.97, correctness 0.94, completeness 0.93
(Ollama on the same 12: 0.92, 0.85, 0.88). Refused 14/14. The judge is the same
Gemini model that wrote the answers, so these are probably optimistic.
Saved in eval/results/quality_sample_gemini.json.
"""
import argparse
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

from src.pipeline import run_pipeline, NO_CONTEXT_ANSWER
from src.config import RERANK_CANDIDATES
from src.generator import GENERATOR_MODEL, TEMPERATURE
from eval.judge import (
    GeminiJudge, JUDGE_MODEL, score_correctness, score_completeness,
    run_metadata, force_utf8_output,
)
from eval.eval_generator_deepeval import check_refusal

load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================

GOLDEN_PATH = "golden/golden_set_v2.json"

TOP_K = 4
RETRIEVAL_THRESHOLD = 0.20          # default cutoff = the saved baselines; change it with --threshold
THRESHOLD = 0.7                     # DeepEval pass mark

METRICS = (
    ("answer_relevancy", AnswerRelevancyMetric),
    ("faithfulness", FaithfulnessMetric),
    ("contextual_relevancy", ContextualRelevancyMetric),
)
REFUSAL_TYPES = ("unanswerable", "out_of_scope")


# ============================================================
# HELPERS
# ============================================================

def load_items(source_id, limit):
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    items = [d for d in data if d["source_id"] == source_id]
    if not items:
        known = sorted({d["source_id"] for d in data})
        raise ValueError(f"No questions for source '{source_id}'. Known sources: {known}")
    if limit is not None:
        items = items[:limit]
    return items


def output_path(source_id, limit, mode, threshold):
    suffix = f"_limit{limit}" if limit is not None else ""
    # "vector" keeps the original file names, so the saved baselines are never overwritten.
    prefix = "pipeline_v2" if mode == "vector" else f"pipeline_v2_{mode}"
    if threshold != RETRIEVAL_THRESHOLD:  # a different cutoff gets its own file name
        suffix += f"_t{threshold:g}"
    return f"eval/results/{prefix}_{source_id}{suffix}.json"


def save_results(path, source_id, limit, rows, mode, threshold):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    output = {
        "config": {
            "generator_model": GENERATOR_MODEL,
            "generator_temperature": TEMPERATURE,
            "judge": JUDGE_MODEL,
            "search_mode": mode,
            "top_k": TOP_K,
            "retrieval_threshold": threshold,
            "rerank_candidates": RERANK_CANDIDATES,
            "deepeval_threshold": THRESHOLD,
            "golden_set": GOLDEN_PATH,
            "source_id": source_id,
            "limit": limit,
            **run_metadata(GOLDEN_PATH),
        },
        "rows": rows,
    }
    with open(path, "w", encoding="utf-8") as f:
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


def check_clarification(judge, question, answer):
    """Ambiguous questions: does the answer ask the user to clarify?"""
    prompt = (
        "A user asked an ambiguous, under-specified question about a source.\n\n"
        f"Question: {question}\n"
        f"Assistant's answer: {answer}\n\n"
        "Does the assistant ask the user to clarify what they mean (for example "
        "by asking which part or which one), instead of simply answering?\n"
        "Reply with exactly one word: YES or NO."
    )
    reply = judge.generate(prompt).strip().upper()
    return reply.startswith("YES"), reply


def score_answerable(item, result, judge, row):
    if not result["retrieval_context"]:
        # Nothing passed the retrieval threshold: judges need context to work.
        print("No chunks retrieved - scoring all metrics as 0.")
        for name, _ in METRICS:
            row[name] = 0.0
            row[name + "_reason"] = "Retriever returned no chunks above the threshold."
        for extra in ("answer_correctness", "answer_completeness"):
            row[extra] = 0.0
            row[extra + "_reason"] = "Retriever returned no chunks above the threshold."
        return

    test_case = LLMTestCase(
        input=item["query"],
        actual_output=result["answer"],
        expected_output=item["ideal_answer"],
        retrieval_context=result["retrieval_context"],
    )
    for name, metric_class in METRICS:
        run_metric(name, metric_class, judge, test_case, row)
    score_correctness(judge, test_case, THRESHOLD, row)
    score_completeness(judge, test_case, THRESHOLD, row)


def score_refusal(item, result, judge, row):
    if result["answer"] == NO_CONTEXT_ANSWER:
        # The pipeline itself refused because retrieval found nothing.
        row["refused"] = True
        row["refusal_method"] = "no_chunks_retrieved"
        print("Refused (no chunks retrieved): True")
        return
    try:
        refused, reply = check_refusal(judge, item["query"], result["answer"])
        row["refused"] = refused
        row["refusal_method"] = "judge"
        row["refusal_judge_reply"] = reply
        print("Refused (judge):", refused)
    except Exception as exc:
        row["refused"] = None
        row["refusal_method"] = "judge_error"
        row["refusal_judge_reply"] = f"Judge error: {exc}"
        print("Refusal check failed:", exc)


def score_ambiguous(item, result, judge, row):
    try:
        asked, reply = check_clarification(judge, item["query"], result["answer"])
        row["asked_clarification"] = asked
        row["clarification_judge_reply"] = reply
        print("Asked for clarification (report only):", asked)
    except Exception as exc:
        row["asked_clarification"] = None
        row["clarification_judge_reply"] = f"Judge error: {exc}"
        print("Clarification check failed:", exc)


# ============================================================
# EVALUATION
# ============================================================

def row_is_complete(row):
    """True if the question finished with no pipeline error and no missing score
    (for example because Gemini failed on one metric). Only complete rows are kept by --resume."""
    if "error" in row:
        return False
    qtype = row.get("question_type")
    if qtype == "answerable":
        needed = [name for name, _ in METRICS] + ["answer_correctness", "answer_completeness"]
        return all(row.get(key) is not None for key in needed)
    if qtype in REFUSAL_TYPES:
        return row.get("refused") is not None
    if qtype == "ambiguous":
        return row.get("asked_clarification") is not None
    return True


def load_finished_rows(path, mode, threshold):
    """For --resume: return {question id: saved row} for questions that already
    finished without a pipeline error. Refuses if the saved run used different
    settings, so results from two different setups are never mixed."""
    if not os.path.exists(path):
        print(f"--resume: no saved file at {path}, starting from question 1.")
        return {}
    with open(path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    old, now = saved["config"], run_metadata(GOLDEN_PATH)
    expected = {
        "golden_hash": now["golden_hash"],
        "generator_model": GENERATOR_MODEL,
        "judge": JUDGE_MODEL,
        "search_mode": mode,
        "top_k": TOP_K,
        "retrieval_threshold": threshold,
    }
    for key, value in expected.items():
        # files saved before --mode existed were all made with the "vector" search
        saved_value = old.get(key, "vector") if key == "search_mode" else old.get(key)
        if saved_value != value:
            raise RuntimeError(
                f"Cannot resume: saved run has {key}={saved_value!r} but now it is "
                f"{value!r}. Run again without --resume."
            )
    finished = {r["id"]: r for r in saved["rows"] if row_is_complete(r)}
    redo = [r["id"] for r in saved["rows"] if not row_is_complete(r)]
    print(f"--resume: keeping {len(finished)} finished question(s) from {path}.")
    if redo:
        print(f"--resume: will redo {len(redo)} question(s) with an error or a missing score: {', '.join(redo)}")
    return finished


def run(source_id, limit, mode="vector", resume=False, threshold=RETRIEVAL_THRESHOLD):
    path = output_path(source_id, limit, mode, threshold)
    items = load_items(source_id, limit)
    finished = load_finished_rows(path, mode, threshold) if resume else {}
    print(f"Loaded {len(items)} questions for source {source_id}.")
    print(f"Generator: {GENERATOR_MODEL} | Judge: {JUDGE_MODEL} | k={TOP_K} | search: {mode} | cutoff: {threshold}")
    print(f"Output: {path}")

    judge = GeminiJudge()
    rows = []

    for index, item in enumerate(items, start=1):
        qtype = item["question_type"]
        if item["id"] in finished:
            print(f"\nQuestion {index}/{len(items)} | {item['id']} already finished - skipped.")
            rows.append(finished[item["id"]])
            continue
        print(f"\n{'=' * 70}\nQuestion {index}/{len(items)} | {item['id']} | {qtype}")
        print("QUESTION:", item["query"])

        row = {
            "id": item["id"],
            "source_id": source_id,
            "source_type": item.get("source_type"),
            "question_type": qtype,
            "query": item["query"],
            "ideal_answer": item["ideal_answer"],
        }

        # ---- run the real pipeline (retriever -> generator) ----
        try:
            result = run_pipeline(
                source_id, item["query"], k=TOP_K, threshold=threshold, mode=mode
            )
        except Exception as exc:
            print("Pipeline failed:", exc)
            row["error"] = f"Pipeline error: {exc}"
            rows.append(row)
            save_results(path, source_id, limit, rows, mode, threshold)
            continue

        row["generated_answer"] = result["answer"]
        row["retrieved"] = result["sources"]
        row["latency"] = result["latency"]
        print("GENERATED ANSWER:", result["answer"])
        print("IDEAL ANSWER:", item["ideal_answer"])
        print(f"Retrieved {len(result['sources'])} chunk(s) | latency {result['latency']}")

        # ---- score it according to its type ----
        if qtype == "answerable":
            score_answerable(item, result, judge, row)
        elif qtype in REFUSAL_TYPES:
            score_refusal(item, result, judge, row)
        elif qtype == "ambiguous":
            score_ambiguous(item, result, judge, row)
        else:
            row["error"] = f"Unknown question_type: {qtype}"

        rows.append(row)
        save_results(path, source_id, limit, rows, mode, threshold)

    return rows, path


def summarize(rows, path):
    print("\n\n" + "=" * 60)
    print("PIPELINE EVALUATION SUMMARY")
    print("=" * 60)

    answerable = [r for r in rows if r["question_type"] == "answerable"]
    print(f"\nAnswerable questions: {len(answerable)}")
    for name in [m[0] for m in METRICS] + ["answer_correctness", "answer_completeness"]:
        scores = [r[name] for r in answerable if r.get(name) is not None]
        avg = round(statistics.mean(scores), 3) if scores else None
        print(f"  {name}: average={avg}, scored={len(scores)}/{len(answerable)}")

    refusal_rows = [r for r in rows if r["question_type"] in REFUSAL_TYPES]
    if refusal_rows:
        for qtype in REFUSAL_TYPES:
            group = [r for r in refusal_rows if r["question_type"] == qtype]
            if group:
                ok = sum(1 for r in group if r.get("refused") is True)
                print(f"\nRefusal accuracy, {qtype}: {ok}/{len(group)}")

    ambiguous = [r for r in rows if r["question_type"] == "ambiguous"]
    if ambiguous:
        asked = sum(1 for r in ambiguous if r.get("asked_clarification") is True)
        print(f"\nAmbiguous (report only): asked for clarification {asked}/{len(ambiguous)}")

    totals = [r["latency"]["total_s"] for r in rows if "latency" in r]
    if totals:
        print(f"\naverage latency: {round(statistics.mean(totals), 1)}s per question")
    print(f"\nResults saved to: {path}")


if __name__ == "__main__":
    force_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="source_id from golden_set_v2.json")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    parser.add_argument("--mode", default="vector", choices=["vector", "hybrid", "hybrid_rerank"],
                        help="search method to test (default vector = the saved baseline setup)")
    parser.add_argument("--threshold", type=float, default=RETRIEVAL_THRESHOLD,
                        help="minimum similarity score for a chunk (default 0.20 = the saved baselines)")
    parser.add_argument("--resume", action="store_true",
                        help="keep finished questions from the saved file and run only the rest")
    args = parser.parse_args()
    try:
        results, out_path = run(args.source, args.limit, mode=args.mode, resume=args.resume, threshold=args.threshold)
        summarize(results, out_path)
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user.")
