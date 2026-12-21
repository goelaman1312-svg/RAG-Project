"""Print one table row per saved evaluation run, ready to paste into RESULT.md.

Run (from the project root):
  python -m eval.summarize_results                 # all pipeline_v2_* and gen_run* files
  python -m eval.summarize_results eval/results/pipeline_v2_doc_bdfaa68d8984.json

Reads only; it never writes files and never calls Gemini.
"""
import glob
import json
import statistics
import sys

PIPELINE_METRICS = ("answer_relevancy", "faithfulness", "contextual_relevancy", "answer_correctness", "answer_completeness")


def avg(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return f"{statistics.mean(values):.3f}" if values else "-"


def summarize(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cfg, rows = data["config"], data["rows"]

    # Old pipeline files have no question_type: every row there was answerable.
    answerable = [r for r in rows if r.get("question_type", "answerable") == "answerable"]
    refusal = [r for r in rows if r.get("question_type") in ("unanswerable", "out_of_scope")]
    ambiguous = [r for r in rows if r.get("question_type") == "ambiguous"]

    # Older generator files have no `refused`; they used `refused_correctly`.
    refused_ok = sum(1 for r in refusal if r.get("refused") is True or r.get("refused_correctly") is True)
    asked = sum(1 for r in ambiguous if r.get("asked_clarification") is True)
    latencies = [r["latency"]["total_s"] for r in rows if "latency" in r]

    return {
        "file": path.replace("\\", "/").split("/")[-1],
        "date": (cfg.get("run_date") or "-")[:10],
        "commit": (cfg.get("git_commit") or "-") + ("*" if cfg.get("git_dirty") else ""),
        "search": cfg.get("search_mode") or ("vector" if "pipeline" in path else "-"),
        "n_ans": len(answerable),
        **{m: avg(answerable, m) for m in PIPELINE_METRICS},
        "refusals": f"{refused_ok}/{len(refusal)}" if refusal else "-",
        "clarify": f"{asked}/{len(ambiguous)}" if ambiguous else "-",
        "latency": f"{statistics.mean(latencies):.1f}" if latencies else "-",
    }


def main(paths):
    paths = paths or sorted(glob.glob("eval/results/pipeline_v2_*.json")) + sorted(glob.glob("eval/results/gen_run*.json")) + sorted(glob.glob("eval/results/pipeline_run*.json"))
    cols = ["file", "date", "commit", "search", "n_ans", *PIPELINE_METRICS, "refusals", "clarify", "latency"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for p in paths:
        s = summarize(p)
        print("| " + " | ".join(str(s[c]) for c in cols) + " |")
    print("\n'-' = metric not in that run. '*' after a commit = uncommitted changes when it ran. "
          "'clarify' is report-only. latency is seconds per question.")


if __name__ == "__main__":
    main(sys.argv[1:])
