# LectureLens

Ask questions about a YouTube video or an uploaded document (PDF, DOCX, TXT, MD).
Answers cite the exact passages they came from: a clickable timestamp for videos, a page number for documents.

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
```

## Evaluation
```
python -m eval.eval_retriever_deepeval
python -m eval.eval_generator_deepeval
python -m eval.eval_pipeline_deepeval
```
Needs `GEMINI_API_KEY` in `.env` (used as the judge model).
