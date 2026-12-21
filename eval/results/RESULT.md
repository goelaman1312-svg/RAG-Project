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
