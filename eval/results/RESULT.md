Run	What changed	Chunks (window / overlap)	k	Recall	Precision
run1	baseline, noisy transcript	60 s / 15 s	4	0.90	0.65
run2	removed repeated caption lines	60 s / 15 s	4	0.95	0.731
run3	fewer chunks	60 s / 15 s	3	0.95	0.758
run4	smaller chunks	30 s / 10 s	4	0.95	0.883

## Pipeline baseline (run 1)
qwen2.5:7b answers, gemini-3.1-flash-lite judge, k=4, retrieval threshold 0.20, chunks 30 s / 10 s, 10 answerable questions (golden/golden_set.json, attribution wording fixed).
File: eval/results/pipeline_run1_baseline.json

Metric	Average
Answer relevancy	0.854
Faithfulness	0.883
Contextual relevancy	0.385
Average latency	17.3 s

Notes: contextual relevancy is the weak point (about 60% of retrieved text is off-topic). g002 faithfulness 0.0 because the chunk with "hundreds of cameras" was not retrieved. Unanswerable, ambiguous and out-of-scope questions are not scored yet.


## Generator baseline (run 2)
qwen2.5:7b (temperature 0.2), gemini-3.1-flash-lite judge, 15 questions from golden/generator_set.json (10 answerable, 5 unanswerable), attribution wording fixed in gen004.
File: eval/results/gen_run2_baseline.json

Metric	Result
Answer relevancy (10 answerable)	0.942
Faithfulness (10 answerable)	0.483
Correct refusals (5 unanswerable)	5/5

Notes: faithfulness is low. Only gen001, gen006 and gen009 scored 1.0. Failures: (1) wording copied from the question that is not in the context (gen004, gen005); (2) over-reading the text (gen007); (3) outside knowledge added, e.g. naming the speaker (gen010). The judge is strict (penalize_ambiguous_claims=True), so part of the gap is judge strictness. Not comparable to gen_run1_full_baseline.json (different rows, gen004 reworded). Target for Phase 3: stricter answer-only-from-context prompt.


## Pipeline baseline v2 (reference for Phase 2 and 3)
qwen2.5:7b answers, gemini-3.1-flash-lite judge, k=4, retrieval threshold 0.20, chunks 30 s / 10 s (videos) and 1000 / 150 characters (PDF). Questions: golden/golden_set_v2.json (56 questions, 3 sources). Run on 2026-12-21 (code commit 840f3db plus the uncommitted --resume and completeness changes).
Files: eval/results/pipeline_v2_Qtl8lJwbd4g.json, pipeline_v2_CqOfi41LfDw.json, pipeline_v2_doc_bdfaa68d8984.json

Source	Answerable	Relevancy	Faithfulness	Context relevancy	Correctness	Completeness	Refusals	Clarified (report only)	Latency
First video (Qtl8lJwbd4g)	10	0.913	0.900	0.385	0.800	0.870	6/6	0/4	7.7 s
StatQuest video (CqOfi41LfDw)	15	0.892	0.961	0.511	0.813	0.787	5/5	0/2	9.2 s
Paper (doc_bdfaa68d8984)	10	0.947	1.000	0.324	0.820	0.780	3/3	0/1	12.5 s

Notes:
- Strong: faithfulness 0.90 to 1.00; refusals 14/14. The first video's context relevancy (0.385) matches v1 exactly, so the test is repeatable.
- Weak: context relevancy 0.32 to 0.51 (retrieval returns a lot of unrelated text) and correctness about 0.8. Target for Phase 2.
- Real mistakes: StatQuest g027 said ReLU (video uses softplus); g029 said two input nodes (it is one); g032 steps in the wrong order. First video: g002 faithfulness 0.0 (the "hundreds of cameras" chunk not retrieved), g005 correctness 0.4. Paper g051 correctness 0.5.
- The app never asks for clarification (0/7). g020 ("How long did it take?") invented "eleven hours". Target for Phase 3.
- A wrong answer can still score faithfulness 1.0, which is why correctness was added.


## Phase 2: better retrieval (hybrid search, reranker, tuning)
Goal: raise contextual relevancy (too much unrelated text reached the answer model) without hurting faithfulness or refusals. Compared against "Baseline v2" above. Same generator (qwen2.5:7b), same judge (gemini-3.1-flash-lite), same questions.

### What was built (all behind the RETRIEVAL_MODE setting in src/config.py)
- vector: meaning search only (the original, used for Baseline v2).
- hybrid: meaning search plus exact-word search (BM25), merged with Reciprocal Rank Fusion.
- hybrid_rerank: hybrid search fetches 8 candidates, then a small cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2) re-scores them against the question and the best 4 are kept.

### Quick retrieval test (no judge; checks whether the chunks come from the place marked in the golden set)
File: eval/eval_retrieval_location.py. 35 answerable questions, k=4, cutoff 0.20.

Search	Right place found	Precision
vector (baseline)	32/35	0.464
hybrid	34/35	0.479
hybrid_rerank	35/35	0.486

Files: eval/results/retrieval_location_baseline.json, retrieval_location_hybrid.json, retrieval_location_hybrid_rerank.json.

### Tuning (same quick test; eval/tune_retrieval.py, eval/results/tuning_step5.json)
- Chunks returned (k): k=2 found 31/35, k=3 34/35, k=4 35/35, k=5 and k=6 35/35 with more unrelated chunks (precision 0.686, 0.581, 0.486, 0.429, 0.371). Chosen: k=4.
- Reranker candidates: 6 and 8 gave 35/35 (precision 0.493); 12 gave 35/35 (0.486); 20 and 30 gave 34/35. Chosen: 8.
- Cutoff score: 0.20 to 0.40 changed nothing; 0.50 stopped 2 of 14 off-topic or unanswerable questions before any chunk was sent; 0.60 stopped 5 of 14. The lowest score of any answerable question was 0.603, so 0.60 would leave no safety margin. Chosen: 0.50.
- Caveat: tuned on the same questions used to measure, and only three settings were varied.

### Full exam, new search vs Baseline v2 (answerable questions)
New settings: hybrid_rerank, k=4, cutoff 0.50, 8 candidates. Files: pipeline_v2_hybrid_rerank_<source>_t0.5.json.

Source	n	Search	Relevancy	Faithfulness	Context relevancy	Correctness	Completeness	Refusals	Clarified (report only)
Paper (doc_bdfaa68d8984)	10	vector (baseline)	0.947	1.000	0.324	0.820	0.780	3/3	0/1
Paper (doc_bdfaa68d8984)	10	hybrid_rerank	0.947	0.850	0.431	0.820	0.840	3/3	0/1
StatQuest (CqOfi41LfDw)	15	vector (baseline)	0.892	0.961	0.511	0.813	0.787	5/5	0/2
StatQuest (CqOfi41LfDw)	15	hybrid_rerank	0.978	1.000	0.514	0.813	0.853	5/5	0/2
First video (Qtl8lJwbd4g)	10	vector (baseline)	0.913	0.900	0.385	0.800	0.870	6/6	0/4
First video (Qtl8lJwbd4g)	10	hybrid_rerank	0.920	0.900	0.437	0.850	0.890	6/6	0/4

Notes:
- Paper: contextual relevancy up on 8 of 10 questions (0.324 to 0.431) and completeness up (0.780 to 0.840). The faithfulness drop (1.000 to 0.850) comes from g048 (0.0) and g044 (0.5), where the answers are almost word-for-word the same as in the baseline run. The judge scored the same answer differently, so this is mostly judge noise, not a real regression.
- StatQuest: answers are more complete (0.787 to 0.853) and more faithful (0.961 to 1.000), but contextual relevancy is unchanged (0.511 to 0.514; better on 6 questions, worse on 4) and correctness is unchanged (0.813).
- The gain is real but uneven: the reranker helped most on the technical paper.
- The baseline StatQuest run has one missing score (g026 contextual relevancy), so its 0.511 is an average over 14 questions; the new run has all 15.
- Latency: median unchanged (StatQuest 8.8 s vs 8.8 s); the StatQuest mean (9.2 s to 13.6 s) is inflated by 3 questions of about 40 s where the reranker model was reloaded after a restart. A search itself takes about 0.3 s with the reranker.
- Refusals stayed perfect. With the 0.50 cutoff, both off-topic StatQuest questions (g041, g042) got no chunks and the app answered "This is not discussed in the video." without calling the answer model.
- With 10 to 15 questions per source and an LLM judge, single-question swings of 0.5 or more happen. Treat differences under about 0.1 as noise.
- Still open (Phase 3): ambiguous questions are answered without asking for clarification (0 of 7 across all three sources: 0/4 first video, 0/2 StatQuest, 0/1 paper).

- First video: contextual relevancy 0.385 to 0.437, correctness 0.800 to 0.850, completeness 0.870 to 0.890; faithfulness and refusals unchanged. Average latency 7.7 s to 13.7 s (the reranker adds time).
