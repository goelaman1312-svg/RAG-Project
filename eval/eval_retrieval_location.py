"""Answer-sheet test for the retriever (no Gemini, no answer writing).

For every answerable question in the golden set we ask the retriever for
chunks, then check by plain counting whether those chunks come from the
place we wrote down in the golden set:
  - videos:    the `timeline` field (for example "00:34-00:40; 01:46-01:48")
  - documents: the `page` field

Only Ollama is needed (for the search embeddings). Runs in seconds.

Examples:
    venv\\Scripts\\python.exe -m eval.eval_retrieval_location
    venv\\Scripts\\python.exe -m eval.eval_retrieval_location --name hybrid --k 4
"""
import argparse
import json
import os
import re
import statistics
import sys

from src.config import CHUNK_WINDOW_SEC, RETRIEVAL_MODE
from src.retriever import retrieve, is_ingested

GOLDEN_PATH = "golden/golden_set_v2.json"
DEFAULT_K = 4
DEFAULT_THRESHOLD = 0.20  # same as the app (src/retriever.py)
RESULTS_DIR = "eval/results"

# one time range such as "00:34-00:40" (any dash character in between)
RANGE_RE = re.compile(r"(\d+):(\d\d)\D+?(\d+):(\d\d)")


def parse_timeline(text):
    """'00:34-00:40; 01:46-01:48' -> [(34, 40), (106, 108)]"""
    ranges = []
    for m in RANGE_RE.finditer(text or ""):
        start = int(m.group(1)) * 60 + int(m.group(2))
        end = int(m.group(3)) * 60 + int(m.group(4))
        if end < start:
            raise ValueError(f"Timeline range ends before it starts: {text!r}")
        ranges.append((start, end))
    return ranges


def load_answerable():
    with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [q for q in data if q.get("question_type") == "answerable"]


def expected_places(item):
    """What counts as 'the right place' for this question."""
    if item.get("source_type") == "document":
        if item.get("page") is None:
            raise ValueError(f"{item['id']}: document question has no page")
        return "page", [int(item["page"])]
    ranges = parse_timeline(item.get("timeline"))
    if not ranges:
        raise ValueError(f"{item['id']}: no readable timeline: {item.get('timeline')!r}")
    return "time", ranges


def chunk_hits_place(chunk, kind, places):
    """Return the set of place indexes (0, 1, ...) this chunk covers."""
    covered = set()
    if kind == "page":
        for i, page in enumerate(places):
            if chunk.get("page") == page:
                covered.add(i)
    else:
        c_start = int(chunk["start_time"])
        c_end = c_start + CHUNK_WINDOW_SEC
        for i, (a, b) in enumerate(places):
            if c_start <= b and c_end >= a:  # the two time ranges overlap
                covered.add(i)
    return covered


def score_question(item, k, threshold, mode):
    kind, places = expected_places(item)
    chunks = retrieve(item["source_id"], item["query"], k=k, threshold=threshold, mode=mode)

    good = []          # does each returned chunk come from the right place?
    covered = set()
    first_hit_rank = None
    for rank, chunk in enumerate(chunks, start=1):
        hit = chunk_hits_place(chunk, kind, places)
        good.append(bool(hit))
        covered |= hit
        if hit and first_hit_rank is None:
            first_hit_rank = rank

    n = len(chunks)
    return {
        "id": item["id"],
        "source_id": item["source_id"],
        "query": item["query"],
        "expected_kind": kind,
        "expected": places,
        "n_chunks": n,
        "found": bool(covered),                              # right place found?
        "coverage": len(covered) / len(places),              # share of right places found
        "precision": (sum(good) / n) if n else 0.0,          # share of returned chunks that are right
        "first_hit_rank": first_hit_rank,
        "returned": [
            {"start_time": c["start_time"], "page": c.get("page"), "score": c["score"], "right_place": g}
            for c, g in zip(chunks, good)
        ],
    }


def avg(values):
    return round(statistics.mean(values), 3) if values else None


def summarize(rows):
    by_source = {}
    for r in rows:
        by_source.setdefault(r["source_id"], []).append(r)

    print("\n" + "=" * 78)
    print(f"{'source':<20}{'n':>4}{'found':>10}{'coverage':>10}{'precision':>11}{'avg chunks':>12}")
    print("-" * 78)
    for source, rs in by_source.items():
        found = sum(r["found"] for r in rs)
        print(
            f"{source:<20}{len(rs):>4}{f'{found}/{len(rs)}':>10}"
            f"{avg([r['coverage'] for r in rs]):>10}{avg([r['precision'] for r in rs]):>11}"
            f"{avg([r['n_chunks'] for r in rs]):>12}"
        )
    found = sum(r["found"] for r in rows)
    print("-" * 78)
    print(
        f"{'ALL':<20}{len(rows):>4}{f'{found}/{len(rows)}':>10}"
        f"{avg([r['coverage'] for r in rows]):>10}{avg([r['precision'] for r in rows]):>11}"
        f"{avg([r['n_chunks'] for r in rows]):>12}"
    )
    missed = [r["id"] for r in rows if not r["found"]]
    print("\nQuestions where the right place was NOT found:", ", ".join(missed) or "none")


def run(name, k, threshold, mode):
    mode = mode or RETRIEVAL_MODE  # record the method that really ran
    items = load_answerable()
    for source in {i["source_id"] for i in items}:
        if not is_ingested(source):
            raise SystemExit(f"Source {source} is not in chroma_store. Ingest it first.")

    rows = []
    for item in items:
        row = score_question(item, k, threshold, mode)
        rows.append(row)
        mark = "found " if row["found"] else "MISSED"
        print(f"{row['id']}  {mark}  precision={row['precision']:.2f}  chunks={row['n_chunks']}")

    summarize(rows)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"retrieval_location_{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "name": name,
                    "golden_set": GOLDEN_PATH,
                    "search_mode": mode,
                    "top_k": k,
                    "retrieval_threshold": threshold,
                    "chunk_window_sec": CHUNK_WINDOW_SEC,
                },
                "rows": rows,
            },
            f, indent=2, ensure_ascii=False,
        )
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Answer-sheet test for the retriever")
    parser.add_argument("--name", default="baseline", help="label for this run (used in the output file name)")
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--mode", default=None, choices=["vector", "hybrid", "hybrid_rerank"],
                        help="search method; default is RETRIEVAL_MODE from the settings")
    args = parser.parse_args()
    run(args.name, args.k, args.threshold, args.mode)
