"""Core logic for the Movie Recommendation Assistant (no Streamlit imports).

Division of labour (as required by the assignment):
  * pandas  -> loading, validation, matching, counts, filters, shortlist, consistency checks
  * Groq LLM -> (1) mood -> genres as JSON, (2) rank the shortlist + write the reasons
Recommendations can only come from the shortlisted CSV rows: every movie_id returned by the
LLM is checked against the shortlist and anything else is dropped.
"""
from __future__ import annotations

import difflib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
PROMPT_DIR = ROOT / "prompts"
SAMPLE_CSV = ROOT / "data" / "movies.csv"

DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_PROMPT_VERSION = "v2"
REQUIRED_COLUMNS = ["movie_id", "title", "language", "genres", "year", "rating", "plot"]
TOP_N = 5
SHORTLIST_SIZE = 15


class CatalogueError(Exception):
    """The uploaded CSV is empty, unreadable or missing required columns."""


class AIServiceError(Exception):
    """The Groq API could not be reached or rejected the request."""


class AIOutputError(Exception):
    """The model answered, but not with usable JSON / usable movie ids."""


# --------------------------------------------------------------------------- catalogue
def parse_genres(value) -> list[str]:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return []
    out: list[str] = []
    for g in str(value).split("|"):
        g = g.strip().title()
        if g and g not in out:
            out.append(g)
    return out


def load_catalogue(source) -> pd.DataFrame:
    """Read + validate a movies CSV (path, file-like object or Streamlit UploadedFile)."""
    try:
        raw = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise CatalogueError("The file is empty. Please upload a CSV that has a header row and movies.") from None
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise CatalogueError(f"This does not look like a valid CSV file ({exc}).") from None
    except Exception as exc:  # noqa: BLE001 - any read problem should become a UI message
        raise CatalogueError(f"Could not read the file as CSV ({exc}).") from None

    raw.columns = [str(c).strip().lower() for c in raw.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise CatalogueError(
            "Wrong file: missing required column(s): "
            + ", ".join(missing)
            + ". Expected columns: "
            + ", ".join(REQUIRED_COLUMNS)
            + "."
        )
    if raw.empty:
        raise CatalogueError("The file has the right columns but no movie rows.")

    df = raw[REQUIRED_COLUMNS].copy()
    df["title"] = df["title"].astype("string").str.strip()
    df = df[df["title"].notna() & (df["title"] != "")]
    df["movie_id"] = df["movie_id"].astype("string").str.strip()
    df = df[df["movie_id"].notna() & (df["movie_id"] != "")]
    df = df.drop_duplicates(subset="movie_id").reset_index(drop=True)
    if df.empty:
        raise CatalogueError("No usable rows found (every row is missing a title or movie_id).")

    df["title"] = df["title"].astype(str)
    df["movie_id"] = df["movie_id"].astype(str)
    df["language"] = df["language"].fillna("Unknown").astype(str).str.strip()
    df["plot"] = df["plot"].fillna("").astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["genre_list"] = df["genres"].apply(parse_genres)
    return df


def get_genre_options(df: pd.DataFrame) -> list[str]:
    return sorted(df["genre_list"].explode().dropna().unique().tolist())


def get_language_options(df: pd.DataFrame) -> list[str]:
    return sorted(df["language"].dropna().unique().tolist())


# --------------------------------------------------------------------------- title matching
def split_titles(text: str | None) -> list[str]:
    return [t.strip() for t in re.split(r"[,\n;]+", text or "") if t.strip()]


def find_titles(df: pd.DataFrame, text: str | None) -> tuple[pd.DataFrame, list[str]]:
    """Match typed titles against the catalogue (exact, then substring, then fuzzy)."""
    lookup: dict[str, int] = {}
    for idx, title in zip(df.index, df["title"]):
        lookup.setdefault(title.lower(), idx)
    keys = list(lookup)

    matched_idx: list[int] = []
    unmatched: list[str] = []
    for name in split_titles(text):
        key = name.lower()
        hit = lookup.get(key)
        if hit is None and len(key) >= 5:
            contains = [k for k in keys if key in k]
            if len(contains) == 1:
                hit = lookup[contains[0]]
        if hit is None:
            close = difflib.get_close_matches(key, keys, n=1, cutoff=0.82)
            if close:
                hit = lookup[close[0]]
        if hit is None:
            unmatched.append(name)
        elif hit not in matched_idx:
            matched_idx.append(hit)
    return df.loc[matched_idx], unmatched


def favourite_genres(fav_df: pd.DataFrame, top: int = 4) -> list[str]:
    if fav_df.empty:
        return []
    counts = fav_df["genre_list"].explode().value_counts()
    return counts.head(top).index.tolist()


# --------------------------------------------------------------------------- mood mapping
MOOD_KEYWORDS: list[tuple[tuple[str, ...], list[str]]] = [
    (("feel good", "feel-good", "happy", "cheer", "fun", "light", "uplift", "laugh", "funny", "comic"),
     ["Comedy", "Romance", "Family", "Musical"]),
    (("thrill", "suspens", "edge", "tense", "gripping", "intense"), ["Thriller", "Mystery", "Crime", "Action"]),
    (("romantic", "romance", "love", "date"), ["Romance", "Drama", "Musical"]),
    (("sad", "emotional", "cry", "melanchol", "heartfelt", "moving"), ["Drama", "Romance", "Biography"]),
    (("scary", "spooky", "horror", "creepy", "fright"), ["Horror", "Thriller", "Mystery"]),
    (("action", "adrenaline", "explosive", "fight", "energetic"), ["Action", "Adventure", "Thriller"]),
    (("adventur", "explor", "travel", "journey"), ["Adventure", "Fantasy", "Action"]),
    (("inspir", "motivat", "true story", "real life", "underdog"), ["Biography", "Sport", "Drama"]),
    (("family", "kids", "children", "wholesome"), ["Family", "Animation", "Comedy"]),
    (("mind", "twist", "puzzle", "mystery", "curious", "clever"), ["Mystery", "Sci-Fi", "Thriller"]),
    (("fantasy", "magical", "dream", "whimsical"), ["Fantasy", "Animation", "Adventure"]),
    (("sci-fi", "futur", "space", "science"), ["Sci-Fi", "Adventure", "Action"]),
    (("histor", "period", "epic"), ["History", "Drama", "War"]),
    (("music", "musical", "song", "dance"), ["Musical", "Romance", "Drama"]),
]


def fallback_mood_genres(mood: str, options: list[str], limit: int = 4) -> list[str]:
    """Plain keyword mapping, used only when the AI is unavailable or returns unusable output."""
    text = mood.lower()
    allowed = {g.lower(): g for g in options}
    out: list[str] = []
    for keywords, genres in MOOD_KEYWORDS:
        if any(k in text for k in keywords):
            for g in genres:
                real = allowed.get(g.lower())
                if real and real not in out:
                    out.append(real)
    return out[:limit]


# --------------------------------------------------------------------------- prompts + LLM
def load_prompt(name: str) -> tuple[str, str]:
    path = PROMPT_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    system, _, user = path.read_text(encoding="utf-8").partition("\n---USER---\n")
    return system.strip(), user.strip()


def fill(template: str, **values) -> str:
    for key, val in values.items():
        template = template.replace("{{" + key + "}}", str(val))
    return template


def get_client(api_key: str | None):
    """Create the Groq client (the only way this app talks to an LLM). Returns None without a key."""
    if not api_key:
        return None
    from groq import Groq  # imported lazily so the logic/tests work without the SDK

    return Groq(api_key=api_key, timeout=30.0, max_retries=1)


def _friendly_error(exc: Exception, model: str) -> str:
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    if status == 401:
        return "Groq rejected the API key (401). Check GROQ_API_KEY."
    if status == 429:
        return "Groq rate limit reached (429). Wait a moment and try again."
    if status in (400, 404):
        return f"Groq could not process the request with model '{model}' ({status}). Check the model name."
    if "Timeout" in name or "Connection" in name:
        return "Could not reach Groq (network problem or timeout)."
    return f"Groq API error ({name})."


def call_llm(client, model: str, system: str, user: str, temperature: float = 0.2) -> str:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        try:
            resp = client.chat.completions.create(
                model=model, messages=messages, temperature=temperature,
                response_format={"type": "json_object"}, max_tokens=1500,
            )
        except Exception as exc:  # some models reject JSON mode; retry once without it
            if getattr(exc, "status_code", None) == 400:
                resp = client.chat.completions.create(
                    model=model, messages=messages, temperature=temperature, max_tokens=1500
                )
            else:
                raise
        return resp.choices[0].message.content or ""
    except Exception as exc:  # noqa: BLE001
        raise AIServiceError(_friendly_error(exc, model)) from exc


def parse_json(text: str):
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip(), flags=re.M).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    raise AIOutputError("The AI did not return valid JSON.")


def mood_to_genres(client, model: str, mood: str, options: list[str]) -> list[str]:
    system, user_tpl = load_prompt("mood_to_genres")
    user = fill(user_tpl, MOOD=mood, GENRES=", ".join(options))
    data = parse_json(call_llm(client, model, system, user))
    raw = data.get("genres") if isinstance(data, dict) else None
    if not isinstance(raw, list):
        raise AIOutputError("The AI's mood mapping had no 'genres' list.")
    allowed = {g.lower(): g for g in options}
    out: list[str] = []
    for g in raw:
        real = allowed.get(str(g).strip().lower())
        if real and real not in out:
            out.append(real)
    return out[:4]


# --------------------------------------------------------------------------- shortlist (pandas)
def build_shortlist(
    df: pd.DataFrame,
    mood_genres: list[str],
    fav_genres: list[str],
    fav_languages: list[str],
    languages: list[str] | None,
    exclude_ids: set[str],
    size: int = SHORTLIST_SIZE,
) -> pd.DataFrame:
    d = df[~df["movie_id"].isin(exclude_ids)]
    if languages:
        d = d[d["language"].isin(languages)]
    if d.empty or not (mood_genres or fav_genres):
        return d.iloc[0:0]
    mood_set, fav_set = set(mood_genres), set(fav_genres)
    d = d.assign(
        mood_hits=d["genre_list"].apply(lambda g: len(mood_set & set(g))),
        fav_hits=d["genre_list"].apply(lambda g: len(fav_set & set(g))),
        lang_bonus=d["language"].isin(fav_languages).astype(float),
    )
    d = d[d["mood_hits"] > 0] if mood_set else d[d["fav_hits"] > 0]
    if d.empty:
        return d
    d = d.assign(score=2 * d["mood_hits"] + d["fav_hits"] + 0.5 * d["lang_bonus"] + d["rating"].fillna(0) / 20)
    return d.sort_values(["score", "rating"], ascending=False).head(size).reset_index(drop=True)


def genre_consistency(recs: list[dict], target_genres: list[str]) -> float | None:
    """Share of recommendations that have at least one of the target genres (computed, not by the LLM)."""
    if not recs or not target_genres:
        return None
    target = set(target_genres)
    hits = pd.Series([bool(target & set(r["genres"])) for r in recs])
    return float(hits.mean())


# --------------------------------------------------------------------------- ranking (LLM)
def _clip(value, limit: int = 300) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()[:limit]


def _records(df: pd.DataFrame, cols: list[str]) -> str:
    sub = df[cols].copy()
    if "year" in sub:
        sub["year"] = sub["year"].astype("Int64")
    return sub.to_json(orient="records", force_ascii=False)


def rank_and_explain(client, model, prompt_version, mood, mood_genres, fav_df, shortlist, n=TOP_N):
    system, user_tpl = load_prompt(f"rank_and_explain_{prompt_version}")
    cols = ["movie_id", "title", "language", "genres", "year", "rating", "plot"]
    user = fill(
        user_tpl,
        MOOD=mood or "(none given)",
        MOOD_GENRES=", ".join(mood_genres) or "(none)",
        FAVOURITES=_records(fav_df, ["title", "genres", "plot"]) if not fav_df.empty else "[]",
        SHORTLIST=_records(shortlist, cols),
    )
    system = fill(system, N=n)
    data = parse_json(call_llm(client, model, system, user))
    items = data.get("recommendations") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise AIOutputError("The AI answer had no 'recommendations' list.")

    id_map = {i.lower(): i for i in shortlist["movie_id"]}
    out, dropped, seen = [], [], set()
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_id = str(item.get("movie_id", "")).strip()
        real_id = id_map.get(raw_id.lower())
        if real_id is None:
            dropped.append(raw_id or "?")  # not in the shortlist -> never shown
            continue
        if real_id in seen:
            continue
        seen.add(real_id)
        out.append({
            "movie_id": real_id,
            "reason": _clip(item.get("reason"), 220),
            "why": _clip(item.get("why_you_may_like_it") or item.get("why"), 320),
        })
    if not out:
        raise AIOutputError("The AI returned no movies from the shortlist.")
    return out[:n], dropped


# --------------------------------------------------------------------------- pipeline
@dataclass
class Result:
    status: str = "ok"  # ok | no_basis | no_match
    mood: str = ""
    mood_genres: list[str] = field(default_factory=list)
    mood_source: str = ""
    fav_matched: pd.DataFrame = field(default_factory=pd.DataFrame)
    fav_unmatched: list[str] = field(default_factory=list)
    watched_matched: pd.DataFrame = field(default_factory=pd.DataFrame)
    watched_unmatched: list[str] = field(default_factory=list)
    shortlist: pd.DataFrame = field(default_factory=pd.DataFrame)
    recs: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    dropped_ids: list[str] = field(default_factory=list)
    target_genres: list[str] = field(default_factory=list)
    consistency: float | None = None


def _rec_row(row: pd.Series, reason: str, why: str, ai: bool) -> dict:
    year = None if pd.isna(row["year"]) else int(row["year"])
    rating = None if pd.isna(row["rating"]) else float(row["rating"])
    return {
        "movie_id": row["movie_id"], "title": row["title"], "year": year, "rating": rating,
        "language": row["language"], "genres": list(row["genre_list"]),
        "reason": reason, "why": why, "ai": ai,
    }


def _pandas_reason(row: pd.Series, target: list[str]) -> str:
    shared = [g for g in row["genre_list"] if g in target]
    bits = f"Matches your {' / '.join(shared)} preference" if shared else "Close to your taste"
    rating = "" if pd.isna(row["rating"]) else f"; rated {row['rating']:.1f}/10"
    return bits + rating + "."


def _pandas_why(row: pd.Series, fav_df: pd.DataFrame) -> str:
    best, best_shared = None, []
    for _, fav in fav_df.iterrows():
        shared = [g for g in row["genre_list"] if g in fav["genre_list"]]
        if len(shared) > len(best_shared):
            best, best_shared = fav["title"], shared
    return f"Shares {', '.join(best_shared)} with your favourite '{best}'." if best else ""


def recommend(df, favourites_text, mood, languages, exclude_watched, watched_text, client,
              model=DEFAULT_MODEL, prompt_version=DEFAULT_PROMPT_VERSION) -> Result:
    res = Result(mood=(mood or "").strip())
    options = get_genre_options(df)

    res.fav_matched, res.fav_unmatched = find_titles(df, favourites_text)
    fav_genres = favourite_genres(res.fav_matched)

    # 1) mood -> genres (AI, with a keyword fallback)
    if res.mood:
        if client is not None:
            try:
                res.mood_genres = mood_to_genres(client, model, res.mood, options)
                res.mood_source = "AI"
            except (AIServiceError, AIOutputError) as exc:
                res.warnings.append(f"AI mood mapping failed: {exc} Using the built-in keyword mapping instead.")
                res.mood_genres = fallback_mood_genres(res.mood, options)
                res.mood_source = "keyword fallback"
        else:
            res.warnings.append("No GROQ_API_KEY found, so the AI is switched off. Using the built-in keyword mapping.")
            res.mood_genres = fallback_mood_genres(res.mood, options)
            res.mood_source = "keyword fallback"
        if not res.mood_genres:
            res.notes.append(
                f"I couldn't link the mood '{res.mood}' to any genre in this catalogue"
                + (", so I'm using your favourites' genres instead." if fav_genres else ".")
            )

    if not res.mood_genres and not fav_genres:
        res.status = "no_basis"
        return res

    res.target_genres = res.mood_genres or fav_genres

    # 2) exclusions
    exclude = set(res.fav_matched["movie_id"])  # you already know your favourites
    if exclude_watched:
        res.watched_matched, res.watched_unmatched = find_titles(df, watched_text)
        exclude |= set(res.watched_matched["movie_id"])

    # 3) shortlist with pandas
    fav_langs = res.fav_matched["language"].unique().tolist() if not res.fav_matched.empty else []
    res.shortlist = build_shortlist(df, res.mood_genres, fav_genres, fav_langs, languages, exclude)
    if res.shortlist.empty:
        res.status = "no_match"
        return res
    if len(res.shortlist) < 3:
        res.notes.append(
            f"Only {len(res.shortlist)} movie(s) in the catalogue match, so that is all I'm showing "
            "- I won't pad the list with titles that don't fit."
        )

    # 4) AI ranking + explanations (validated against the shortlist)
    ai_items: list[dict] = []
    if client is not None:
        try:
            ai_items, res.dropped_ids = rank_and_explain(
                client, model, prompt_version, res.mood, res.mood_genres, res.fav_matched, res.shortlist
            )
        except (AIServiceError, AIOutputError) as exc:
            res.warnings.append(f"AI ranking failed: {exc} Showing the pandas-ranked shortlist without AI notes.")
    else:
        res.warnings.append("AI notes unavailable without an API key. Showing the pandas-ranked shortlist.")

    by_id = res.shortlist.set_index("movie_id", drop=False)
    recs = [_rec_row(by_id.loc[i["movie_id"]], i["reason"], i["why"], True) for i in ai_items]
    wanted = min(TOP_N, len(res.shortlist))
    if len(recs) < wanted:  # top up from the pandas ranking (still shortlist-only)
        used = {r["movie_id"] for r in recs}
        for _, row in res.shortlist.iterrows():
            if len(recs) >= wanted:
                break
            if row["movie_id"] not in used:
                recs.append(_rec_row(row, _pandas_reason(row, res.target_genres), _pandas_why(row, res.fav_matched), False))
    res.recs = recs
    res.consistency = genre_consistency(recs, res.target_genres)
    return res
