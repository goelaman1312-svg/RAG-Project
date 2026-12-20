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
