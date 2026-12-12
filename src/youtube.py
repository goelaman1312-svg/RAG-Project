"""YouTube-specific ingestion: parse a video id and turn its transcript into chunks."""
import re
from typing import Any, Dict, List

from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    RequestBlocked,
)


class TranscriptError(Exception):
    """Transcript could not be fetched. Carries a suggested HTTP status."""

    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.status_code = status_code


def extract_video_id(url_or_id: str) -> str:
    regex = r"(?:v=|\/([0-9A-Za-z_-]{11}).*|list=|\/embed\/|\/v\/|youtu\.be\/|\/shorts\/)([0-9A-Za-z_-]{11})"
    match = re.search(regex, url_or_id)
    if match:
        return match.group(1) or match.group(2)
    if re.fullmatch(r"[0-9A-Za-z_-]{11}", url_or_id):
        return url_or_id
    raise ValueError("Invalid YouTube URL or Video ID format.")


def get_overlapping_time_chunks(video_id: str, window_sec: int, overlap_sec: int) -> List[Dict[str, Any]]:
    """Group transcript entries into overlapping time windows, keeping start timestamps."""
    try:
        transcript = YouTubeTranscriptApi().fetch(video_id, languages=["en", "hi"]).to_raw_data()
    except (TranscriptsDisabled, NoTranscriptFound):
        raise TranscriptError("Subtitles or transcripts are disabled/unavailable for this video.", 404)
    except RequestBlocked:
        raise TranscriptError("YouTube blocked the transcript request. Try again later.", 503)
    except Exception as e:
        raise TranscriptError(f"Failed to retrieve transcript: {e}", 500)

    if not transcript:
        return []

    video_duration = transcript[-1]["start"] + transcript[-1]["duration"]
    chunks = []
    current_start = 0.0

    while current_start < video_duration:
        current_end = current_start + window_sec

        window_texts = []
        for item in transcript:
            if current_start <= item["start"] < current_end:
                line = item["text"].replace("​", "").strip()
                if line and (not window_texts or line != window_texts[-1]):
                    window_texts.append(line)

        if window_texts:
            chunks.append({"text": " ".join(window_texts), "start_time": int(current_start)})

        current_start += window_sec - overlap_sec

    return chunks
