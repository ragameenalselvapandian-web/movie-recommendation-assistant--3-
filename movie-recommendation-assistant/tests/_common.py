"""Shared helpers for the offline and live test runners."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import recommender as rec  # noqa: E402

LOG = ROOT / "test-log.md"


def update_section(name: str, body: str) -> None:
    """Replace (or append) the block between <!-- BEGIN name --> and <!-- END name --> in test-log.md."""
    begin, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
    text = LOG.read_text(encoding="utf-8") if LOG.exists() else ""
    block = f"{begin}\n{body.strip()}\n{end}"
    if begin in text and end in text:
        head, rest = text.split(begin, 1)
        _, tail = rest.split(end, 1)
        text = head + block + tail
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    LOG.write_text(text, encoding="utf-8")


class StubClient:
    """Minimal stand-in for the Groq client, used only by the offline tests."""

    def __init__(self, mood_genres=None, extra_ids=None, raw=None, fail=None):
        self.mood_genres = mood_genres or {}
        self.extra_ids = extra_ids or []
        self.raw = raw
        self.fail = fail
        self.chat = self
        self.completions = self

    def create(self, model, messages, **kwargs):
        if self.fail:
            raise self.fail
        user = messages[-1]["content"]
        if "Allowed genres" in user:
            mood = user.split("Mood:", 1)[1].split("\n", 1)[0].strip().lower()
            text = json.dumps({"genres": self.mood_genres.get(mood, [])})
        elif self.raw is not None:
            text = self.raw
        else:
            shortlist = json.loads(user.split("SHORTLIST:\n", 1)[1].strip().splitlines()[0])
            ids = self.extra_ids + [m["movie_id"] for m in shortlist[:5]]
            text = json.dumps({"recommendations": [
                {"movie_id": i, "reason": "Fits the mood.", "why_you_may_like_it": "Similar to your favourites."} for i in ids
            ]})
        msg = type("M", (), {"content": text})
        choice = type("C", (), {"message": msg})
        return type("R", (), {"choices": [choice]})
