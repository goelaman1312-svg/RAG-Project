"""Operations evaluation: how fast, how reliable and how expensive is the app?

For every question it runs the same steps as the live-typing chat route in
src/main.py (search -> rerank -> build prompt -> stream the answer) and times
each one. No app code is changed: the script only watches from outside.

Run (from the project root):
  python -m eval.eval_operations              # 20 questions, 3 rounds
  python -m eval.eval_operations --resume     # continue a stopped run

Writes eval/results/operations.json (the summary is at the top of the file).

LAST RUN (2026-12-25, qwen2.5:7b, 20 questions x 3 rounds = 60 runs):
  success 60/60 (100%), errors 0, timeouts 0
  total time        average 6.0 s   median 4.3 s   p95 17.2 s
  first word        average 1.4 s   median 0.8 s   p95 3.2 s
  search            average 0.10 s      rerank  average 0.29 s
  writing answer    average 5.9 s   (almost all of the time)
  tokens            input 904, output 33 (averages, runs that used the model)
  context           4 chunks, about 2400 characters
  estimated cost    $0.26 per 1000 questions (Gemini 3.1 Flash-Lite prices)
  cold start        44 s for the very first question
This measures speed and reliability, NOT whether the answers are correct.
"""
import argparse
import json
import statistics
import time

from src import retriever
from src.generator import llm, build_prompt, GENERATOR_MODEL
from eval.judge import run_metadata, force_utf8_output

QUESTIONS_PATH = "golden/operations_set.json"
RESULTS_PATH = "eval/results/operations.json"
ROUNDS = 3
TIMEOUT_SECONDS = 300  # the frontend gives up after this long

# Price of Gemini 3.1 Flash-Lite in US dollars per 1 million tokens.
# The app runs a free local model, so this answers: "what would it cost on a paid model?"
PRICE_PER_MILLION_INPUT = 0.25
PRICE_PER_MILLION_OUTPUT = 1.50


# ------------------------------------------------------------ timing the search
# The retriever does "search" and then "rerank" inside one function call.
# To time them separately we wrap the two inner functions with a stopwatch.
stage_times = {}


def timed(stage, function):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = function(*args, **kwargs)
        stage_times[stage] = time.perf_counter() - start
        return result

    return wrapper


def add_stopwatches():
    retriever._hybrid_search = timed("search", retriever._hybrid_search)
    reranker = retriever._get_reranker()
    reranker.predict = timed("rerank", reranker.predict)


# ------------------------------------------------------------ one question
def run_question(item):
    """Ask one question and return all its measurements."""
    stage_times.clear()
    row = {"id": item["id"], "case": item["case"], "query": item["query"], "success": False}
    start = time.perf_counter()

    try:
        sources = retriever.retrieve(item["source_id"], item["query"])
        row["search_s"] = stage_times.get("search", 0.0)
        row["rerank_s"] = stage_times.get("rerank", 0.0)
        row["chunks"] = len(sources)
        row["context_chars"] = sum(len(s["text"]) for s in sources)
        row["model_called"] = bool(sources)

        if sources:
            prompt_start = time.perf_counter()
            prompt = build_prompt(item["query"], sources)
            row["prompt_s"] = time.perf_counter() - prompt_start

            generation_start = time.perf_counter()
            answer = ""
            for piece in llm.stream(prompt):
                if piece.content and "first_token_s" not in row:
                    row["first_token_s"] = time.perf_counter() - start
                answer += piece.content
                if piece.usage_metadata:
                    row["input_tokens"] = piece.usage_metadata["input_tokens"]
                    row["output_tokens"] = piece.usage_metadata["output_tokens"]
            row["generation_s"] = time.perf_counter() - generation_start
        else:
            # Nothing relevant was found, so the app refuses without using the model.
            answer = "This topic is not discussed in the source."
            row["input_tokens"] = 0
            row["output_tokens"] = 0

        row["answer"] = answer
        row["success"] = bool(answer.strip())
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"

    row["total_s"] = time.perf_counter() - start
    row["timed_out"] = row["total_s"] > TIMEOUT_SECONDS
    row["cost_usd"] = (
        row.get("input_tokens", 0) * PRICE_PER_MILLION_INPUT
        + row.get("output_tokens", 0) * PRICE_PER_MILLION_OUTPUT
    ) / 1_000_000
    return row


# ------------------------------------------------------------ summary
def p95(values):
    """The value that 95 out of 100 measurements are at or below."""
    ordered = sorted(values)
    position = max(0, round(0.95 * len(ordered)) - 1)
    return ordered[position]


def describe(rows, key):
    values = [row[key] for row in rows if key in row]
    if not values:
        return None
    return {
        "average": round(statistics.mean(values), 3),
        "median": round(statistics.median(values), 3),
        "p95": round(p95(values), 3),
    }


def build_summary(rows, cold_start_s):
    good = [row for row in rows if row["success"] and not row["timed_out"]]
    used_model = [row for row in good if row["model_called"]]
    total_cost = sum(row["cost_usd"] for row in rows)

    return {
        "runs": len(rows),
        "success_rate_percent": round(100 * len(good) / len(rows), 1),
        "errors": sum("error" in row for row in rows),
        "timeouts": sum(row["timed_out"] for row in rows),
        "runs_without_model_call": len(good) - len(used_model),
        "cold_start_s": round(cold_start_s, 2),
        "total_seconds": describe(good, "total_s"),
        "first_token_seconds": describe(used_model, "first_token_s"),
        "search_seconds": describe(good, "search_s"),
        "rerank_seconds": describe(good, "rerank_s"),
        "prompt_build_seconds": describe(used_model, "prompt_s"),
        "generation_seconds": describe(used_model, "generation_s"),
        "context_characters": describe(used_model, "context_chars"),
        "context_chunks": describe(used_model, "chunks"),
        "input_tokens": describe(used_model, "input_tokens"),
        "output_tokens": describe(used_model, "output_tokens"),
        "cost_per_query_usd": round(total_cost / len(rows), 6),
        "cost_per_1000_queries_usd": round(1000 * total_cost / len(rows), 3),
    }


def save(rows, cold_start_s):
    output = {
        "summary": build_summary(rows, cold_start_s),
        "config": {
            "model": GENERATOR_MODEL,
            "price_per_million_input_usd": PRICE_PER_MILLION_INPUT,
            "price_per_million_output_usd": PRICE_PER_MILLION_OUTPUT,
            "timeout_seconds": TIMEOUT_SECONDS,
            **run_metadata(QUESTIONS_PATH),
        },
        "runs": rows,
    }
    with open(RESULTS_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False)


# ------------------------------------------------------------ main
def main(resume):
    with open(QUESTIONS_PATH, encoding="utf-8") as file:
        questions = json.load(file)

    rows, cold_start_s = [], None
    if resume:
        with open(RESULTS_PATH, encoding="utf-8") as file:
            saved = json.load(file)
        rows, cold_start_s = saved["runs"], saved["summary"]["cold_start_s"]
    done = {(row["round"], row["id"]) for row in rows}

    # The first question is slow because the models are still loading.
    # Measure it once on its own and keep it out of the averages.
    warm_up_start = time.perf_counter()
    add_stopwatches()  # this also loads the reranker model
    run_question(questions[0])
    warm_up_s = time.perf_counter() - warm_up_start
    if cold_start_s is None:
        cold_start_s = warm_up_s
    print(f"Warm-up took {warm_up_s:.1f}s")

    for round_number in range(1, ROUNDS + 1):
        for item in questions:
            if (round_number, item["id"]) in done:
                continue
            row = run_question(item)
            row["round"] = round_number
            rows.append(row)
            save(rows, cold_start_s)
            print(f"round {round_number} {item['id']} {row['total_s']:6.1f}s  "
                  f"{'ok' if row['success'] else row.get('error')}  ({item['case']})", flush=True)

    print(json.dumps(build_summary(rows, cold_start_s), indent=2))


if __name__ == "__main__":
    force_utf8_output()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--resume", action="store_true", help="skip runs already saved")
    main(parser.parse_args().resume)
