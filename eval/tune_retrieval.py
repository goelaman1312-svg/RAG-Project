"""Step 5 tuning: many search settings, scored with the free answer-sheet test.
Also counts how many 'should refuse' questions get NO chunks at all (a search-stage refusal).
No Gemini needed; takes about 5 minutes. Needs Ollama running.

Run from the project root:  venv\\Scripts\\python.exe -m eval.tune_retrieval
Writes eval/results/tuning_step5.json (overwrites the saved one)."""
import json, statistics, sys, time
sys.path.insert(0, ".")
import src.retriever as R
from eval.eval_retrieval_location import load_answerable, score_question

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
answerable = load_answerable()
golden = json.load(open("golden/golden_set_v2.json", encoding="utf-8"))
refuse_qs = [q for q in golden if q["question_type"] in ("unanswerable", "out_of_scope")]

CONFIGS = [  # (label, mode, k, threshold, rerank_candidates)
    ("vector k4 t.20 (baseline)", "vector", 4, 0.20, 12),
    ("hybrid k4 t.20", "hybrid", 4, 0.20, 12),
    ("rerank cand12 k4 t.20 (current)", "hybrid_rerank", 4, 0.20, 12),
    # how many chunks to return
    ("rerank cand12 k2", "hybrid_rerank", 2, 0.20, 12),
    ("rerank cand12 k3", "hybrid_rerank", 3, 0.20, 12),
    ("rerank cand12 k5", "hybrid_rerank", 5, 0.20, 12),
    ("rerank cand12 k6", "hybrid_rerank", 6, 0.20, 12),
    # how many candidates the reranker sees
    ("rerank cand6 k4", "hybrid_rerank", 4, 0.20, 6),
    ("rerank cand8 k4", "hybrid_rerank", 4, 0.20, 8),
    ("rerank cand20 k4", "hybrid_rerank", 4, 0.20, 20),
    ("rerank cand30 k4", "hybrid_rerank", 4, 0.20, 30),
    # cut-off score
    ("rerank cand12 k4 t.30", "hybrid_rerank", 4, 0.30, 12),
    ("rerank cand12 k4 t.40", "hybrid_rerank", 4, 0.40, 12),
    ("rerank cand12 k4 t.50", "hybrid_rerank", 4, 0.50, 12),
    ("rerank cand12 k4 t.60", "hybrid_rerank", 4, 0.60, 12),
]

out = []
print(f"{'setting':<34}{'found':>7}{'cover':>7}{'prec':>7}{'chunks':>8}{'refuse@search':>15}")
for label, mode, k, thr, cand in CONFIGS:
    R.RERANK_CANDIDATES = cand
    t0 = time.time()
    rows = [score_question(i, k, thr, mode) for i in answerable]
    refused = sum(1 for q in refuse_qs if not R.retrieve(q["source_id"], q["query"], k=k, threshold=thr, mode=mode))
    found = sum(r["found"] for r in rows)
    res = {
        "setting": label, "mode": mode, "k": k, "threshold": thr, "rerank_candidates": cand,
        "found": found, "n": len(rows),
        "coverage": round(statistics.mean(r["coverage"] for r in rows), 3),
        "precision": round(statistics.mean(r["precision"] for r in rows), 3),
        "avg_chunks": round(statistics.mean(r["n_chunks"] for r in rows), 2),
        "refused_at_search": refused, "n_refuse_questions": len(refuse_qs),
        "missed": [r["id"] for r in rows if not r["found"]],
        "seconds": round(time.time() - t0),
    }
    out.append(res)
    print(f"{label:<34}{str(found)+'/'+str(len(rows)):>7}{res['coverage']:>7}{res['precision']:>7}{res['avg_chunks']:>8}{str(refused)+'/'+str(len(refuse_qs)):>15}", flush=True)

json.dump(out, open("eval/results/tuning_step5.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("saved eval/results/tuning_step5.json")
