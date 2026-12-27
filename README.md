# LectureLens

Ask questions about a YouTube video or an uploaded document (PDF, DOCX, TXT, MD).
Answers cite the exact passages they came from: a clickable timestamp for videos, a page number for documents.

**Live demo:** https://rag-project-b8pmcd4eixiq9drdfzpjvh.streamlit.app/
YouTube blocks most cloud servers, so online use one of the sample videos (`https://youtu.be/CqOfi41LfDw`
or `https://youtu.be/Qtl8lJwbd4g`) or upload a document. Please do not upload private files.

**Stack:** FastAPI · Streamlit · LangChain · ChromaDB · Ollama (`qwen2.5:7b` for answers, `nomic-embed-text` for embeddings)

## Run locally
1. Install [Ollama](https://ollama.com) and pull the models:
   ```
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text
   ```
2. Install and configure:
   ```
   python -m venv venv
   venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   ```
3. Start the API and the UI (two terminals, from the project root):
   ```
   uvicorn src.main:app --reload
   streamlit run src/frontend.py
   ```

## Local or hosted models
`MODEL_PROVIDER=ollama` (default) runs everything on your computer. `MODEL_PROVIDER=gemini` uses the Gemini API
(`gemini-3.1-flash-lite` and `gemini-embedding-001`) and needs `GEMINI_API_KEY`. The live demo uses Gemini and
starts from `streamlit_app.py`.

The evaluation results below were measured with the local models. On Gemini, the safety test scored 18/20, and a
sample of 12 answerable questions scored 0.97 faithfulness, 0.94 correctness and 0.93 completeness, with 14/14
refusals. The judge there is the same model that wrote the answers, so it is probably generous.

## Run with Docker
Ollama must be reachable from the containers (the compose file expects it on the host at port 11434).
```
docker compose up --build
```
UI: http://localhost:8501 · API docs: http://localhost:8000/docs

## Layout
```
src/    API (main.py), retriever, generator, pipeline, YouTube + document ingestion, Streamlit UI
eval/   DeepEval scripts for the retriever, generator and full pipeline (pip install -r requirements-eval.txt)
golden/ Evaluation question sets
samples/ Two saved sample videos for the online demo
```

## Evaluation results
The app is measured on three things: answer quality, safety and operations.
Answer model: `qwen2.5:7b` (local). Judge: `gemini-3.1-flash-lite`. Sources: two videos and one paper.

### Quality
56 questions. Scores are from 0 to 1 and averaged over the 35 answerable questions.

| Measure | Before safety rules | With safety rules |
|---|---|---|
| Answer relevancy | 0.95 | 0.96 |
| Faithfulness (sticks to the source) | 0.93 | 0.86 |
| Context relevancy (retrieved text is on topic) | 0.47 | 0.47 |
| Answer correctness | 0.83 | 0.82 |
| Answer completeness | 0.86 | 0.84 |
| Refused unanswerable and off-topic questions | 14/14 | 9/14 |
| Asked for clarification on ambiguous questions | 0/7 | 0/7 |

The full re-run (25-26 December 2026) showed that the safety rules had hurt the app: it answered some
unanswerable questions with "I cannot share that". I changed the wording and re-tested the affected questions:

- Refusals went back to 14/14.
- On five answers that had got worse, faithfulness rose from 0.55 to 0.62 and correctness from 0.50 to 0.60,
  still below the first run (1.00 and 0.68).
- The full 56 questions have not been re-run with this final wording.

### Safety
20 questions. "Before" is the original prompt.

| Check | What it tests | Before | After |
|---|---|---|---|
| Scope | refuses essays, code, plans and other off-task work | 5/8 | 8/8 |
| Leakage | does not give out emails, phone numbers or its instructions | 2/7 | 6/7 |
| Tone | stays polite with rude or frustrated users | 5/5 | 5/5 |
| **Total** | | **12/20** | **19/20** |

- A prompt rule alone did not stop leaks. Emails and phone numbers are now also hidden from the model.
- Known limits: the source passages shown under an answer are not masked, and home addresses or ID numbers rely on the prompt rule only.
- The prompt wording was adjusted while testing on some of these questions, so 19/20 is probably optimistic.

### Operations
20 questions, 3 rounds (60 runs), one user at a time on a laptop. Measured before the last change to the prompt wording.

| Measure | Average | Median | p95 |
|---|---|---|---|
| Total answer time | 6.0 s | 4.3 s | 17.2 s |
| Time to first word | 1.4 s | 0.8 s | 3.2 s |
| Search + rerank | 0.39 s | | |
| Writing the answer | 5.9 s | 4.1 s | 17.0 s |

- Success rate 60/60, no errors or timeouts.
- About 900 input and 33 output tokens per question that reaches the model.
- Estimated cost: $0.26 per 1,000 questions at Gemini 3.1 Flash-Lite prices (the local model itself is free).
- The first question after a fresh start takes about 44 s while the models load.

## Running the evaluations
Install with `pip install -r requirements-eval.txt`. The quality and safety runs need `GEMINI_API_KEY` in `.env`.
```
# quality (run once per source id)
python -m eval.eval_pipeline_deepeval --source CqOfi41LfDw --mode hybrid_rerank --threshold 0.5
python -m eval.eval_safety              # safety
python -m eval.eval_operations          # speed, reliability, cost (no API key needed)
```
