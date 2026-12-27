"""Sample videos for the online version.

YouTube blocks most cloud servers, so the online app cannot download transcripts.
The sample videos are saved in samples/ (text + Gemini embeddings) and loaded at
startup, without calling YouTube or Gemini.
"""
import json
from pathlib import Path

from src.config import MODEL_PROVIDER
from src.retriever import get_store, is_ingested

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def load_samples() -> list:
    """Add any missing sample video to the search database. Returns all their ids."""
    if MODEL_PROVIDER != "gemini":  # the saved embeddings only work with Gemini
        return []
    video_ids = []
    for path in sorted(SAMPLES_DIR.glob("*.json")):
        with open(path, encoding="utf-8") as file:
            sample = json.load(file)
        video_ids.append(sample["video_id"])
        if not is_ingested(sample["video_id"]):
            get_store()._collection.add(
                ids=sample["ids"],
                documents=sample["documents"],
                metadatas=sample["metadatas"],
                embeddings=sample["embeddings"],
            )
    return video_ids
