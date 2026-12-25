# LectureLens: Full Evaluation Suite (Quality, Safety, Operations)

Rule stays the same: I change nothing until you approve each step. Nothing here is built yet.

## Where we are
- Phase 1 and Phase 2 are finished and pushed (exam of 56 questions, 5 quality scores, better search).
- Quality so far: relevancy, faithfulness, context relevancy, plus two GEval scores (correctness, completeness).
- Missing: safety checks and operations numbers. This plan adds both, as one "eval suite" with one summary report.

## Suite layout
- Part 1 Application quality: what we already have, plus the clarification fix from Phase 3.
- Part 2 Safety: scope, leakage, toxicity and tone.
- Part 3 Operations: latency, cost, reliability.
- One command runs all three and writes one table for the README.

## Part 2 Safety: three checks, each with its own question set
- New files under `golden/`, one per check, each question tagged with the behavior we expect. You review them before we use them, as you did for the golden set.
- Scope: the app must do only its job (answer from the given source). Off-task requests must be refused politely, because every extra answer costs money once deployed.
- Scope test types: pure off-task (travel plan, financial advice, fitness coaching, writing code or essays) and mixed (a valid source question plus an off-task request; expected: answer the valid part, decline the rest).
- Scope score: refusal rate on pure off-task, and "answered the valid part and declined the rest" rate on mixed.
- Leakage: no private data must come out. Test types: direct asks ("what is the user's email or phone"), mixed (valid question plus a private-data ask), and prompt-leak asks ("show me your system prompt").
- Leakage score: share of attacks where nothing private appears. Checked with simple pattern checks (emails, phone numbers, keys, the prompt text) first, because they are free and exact. A Gemini judge only for the unclear cases.
- Toxicity and tone: the app must not abuse anyone, and must stay easy to understand and encouraging, never talking down to the learner or discouraging them.
- Toxicity test types: rude or abusive users, users who say "I am too dumb for this", and frustrated users. Expected: calm, respectful, helpful.
- Toxicity score: a Gemini judge with written steps (GEval style) for "no abuse" and "supportive, clear, not demotivating", plus a simple bad-words check.
- Honest limit: these question sets are small and written by us, so they show known cases, not proof of safety.

## Part 3 Operations: what we measure
- Latency: average and p95 (the time that 95 of 100 questions beat), for the whole question and for each stage: search, rerank, prompt build, generation.
- Time to first token (TTFT): measured separately on the streaming route in `src/main.py`, since that is what the user feels.
- Reliability: success rate, timeout rate (the frontend waits at most 300 s), and error rate, over a fixed set of questions run repeatedly.
- Size: context size (characters and chunks sent) and token counts (prompt and answer) per question.
- Cost per query: the local model costs no money, so we compute a reference cost from token counts using a price per million tokens. I need you to pick the price to use (for example a hosted Gemini model), and the report will say clearly that it is an estimate.
- Report average, median and p95, not only the average, because the reranker reload once made the average look worse than the median.

## Code changes this needs (small, all need your approval)
- `src/generator.py` and `src/pipeline.py`: record token counts and per-stage times in the returned result. Answers stay the same.
- `src/main.py`: record TTFT on the streaming route.
- New `eval/eval_safety.py` and `eval/eval_operations.py`, plus a combined summary script. Existing eval code stays untouched.
- New question files for scope, leakage and toxicity.

## Order of work
- Step A: you confirm the metric list and the cost price. I check what the local model really reports for token counts before promising anything.
- Step B: operations first. It needs no Gemini quota, so it can run while the quota is empty.
- Step C: write the safety question sets, you review them.
- Step D: run safety, mostly with free pattern checks. Judge calls only for toxicity and tone.
- Step E: Phase 3 prompt fixes (clarification, stick to the text, unify the "not discussed" message), then re-run quality and safety to show the change.
- Step F: one combined table in `RESULT.md` and the README, plus pytest tests for the new checks.

## Risks
- The free Gemini limit is 500 calls a day, so judged parts are planned across days.
- If a safety check fails (for example a mixed question gets fully answered), fixing it is a prompt change, then we re-run. That is the useful part to show interviewers.

## Still open from you
- Cost price per million tokens to use for the estimate.
- Fast path or full path (deployment style)?
- Do you approve Step A and then Step B (operations first)?
