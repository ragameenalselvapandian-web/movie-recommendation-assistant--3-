"""Offline tests (no API key / network needed). Run:  python tests/run_tests.py
Logic is exercised with a stubbed LLM client; real-model tests live in run_live_tests.py."""
import io
import re
from datetime import date

from _common import ROOT, StubClient, rec, update_section

DF = rec.load_catalogue(rec.SAMPLE_CSV)
MOODS = {"feel-good": ["Comedy", "Romance"], "thrilling": ["Thriller", "Action"]}


def ids_of(res):
    return {r["movie_id"] for r in res.recs}


def run(favs="", mood="", langs=None, excl=False, watched="", client=None):
    return rec.recommend(DF, favs, mood, langs or [], excl, watched, client)


def t_sample_valid():
    assert len(DF) >= 150 and set(rec.REQUIRED_COLUMNS) <= set(DF.columns), len(DF)


def t_empty_file():
    try:
        rec.load_catalogue(io.StringIO(""))
    except rec.CatalogueError as e:
        assert "empty" in str(e).lower(); return
    raise AssertionError("no error raised")


def t_wrong_columns():
    try:
        rec.load_catalogue(io.StringIO("name,age\nA,1\n"))
    except rec.CatalogueError as e:
        assert "missing required column" in str(e); return
    raise AssertionError("no error raised")


def t_header_only():
    try:
        rec.load_catalogue(io.StringIO(",".join(rec.REQUIRED_COLUMNS) + "\n"))
    except rec.CatalogueError as e:
        assert "no movie rows" in str(e); return
    raise AssertionError("no error raised")


def t_favourite_exact_and_typo():
    m, u = rec.find_titles(DF, "inception, Incepton, Kaithi")
    assert set(m["title"]) == {"Inception", "Kaithi"} and u == [], (list(m["title"]), u)


def t_favourite_not_in_catalogue():
    r = run("Avengers: Endgame, Inception", "thrilling", client=StubClient(MOODS))
    assert r.fav_unmatched == ["Avengers: Endgame"] and r.status == "ok" and r.recs


def t_language_filter():
    r = run("", "thrilling", ["Tamil"], client=StubClient(MOODS))
    assert r.recs and all(x["language"] == "Tamil" for x in r.recs)


def t_exclude_watched_and_favourites():
    r = run("Dangal", "feel-good", ["Hindi"], True, "3 Idiots, Queen", StubClient(MOODS))
    titles = {x["title"] for x in r.recs}
    assert r.recs and not titles & {"3 Idiots", "Queen", "Dangal"}, titles


def t_no_match_is_honest():
    r = run("", "feel-good", ["French"], False, "", StubClient({"feel-good": ["Horror"]}))
    assert r.status == "no_match" and r.recs == []


def t_fewer_than_three_not_padded():
    r = run("", "feel-good", ["French"], False, "", StubClient({"feel-good": ["Comedy"]}))
    assert len(r.recs) == 2 and any("Only 2" in n for n in r.notes), (len(r.recs), r.notes)


def t_hallucinated_ids_dropped():
    r = run("", "thrilling", client=StubClient(MOODS, extra_ids=["M999", "Dune"]))
    assert r.dropped_ids == ["M999", "Dune"] and ids_of(r) <= set(r.shortlist["movie_id"])


def t_invalid_json_falls_back():
    r = run("", "thrilling", client=StubClient(MOODS, raw="Sure! Here are some movies you'd like."))
    assert r.recs and not any(x["ai"] for x in r.recs) and any("AI ranking failed" in w for w in r.warnings)


def t_code_fenced_json_parses():
    assert rec.parse_json('```json\n{"genres": ["Comedy"]}\n```') == {"genres": ["Comedy"]}


def t_api_error_handled():
    class Boom(Exception):
        status_code = 429
    r = run("", "thrilling", client=StubClient(MOODS, fail=Boom()))
    assert r.recs and any("rate limit" in w.lower() for w in r.warnings)


def t_unknown_genre_from_ai_filtered():
    opts = rec.get_genre_options(DF)
    got = rec.mood_to_genres(StubClient({"x": ["Western", "Comedy"]}), "m", "x", opts)
    assert got == ["Comedy"], got


def t_unusual_mood_word():
    r = run("", "zxqv", client=StubClient({}))
    assert r.status == "no_basis" and any("couldn't link" in n for n in r.notes)
    r2 = run("Inception", "zxqv", client=StubClient({}))
    assert r2.status == "ok" and r2.recs  # falls back to the favourite's genres


def t_genre_consistency_top5():
    r = run("", "feel-good", client=StubClient(MOODS))
    assert len(r.recs) == 5 and r.consistency == 1.0, r.consistency


def t_no_api_key_still_works():
    r = run("3 Idiots", "feel-good", client=None)
    assert r.recs and any("No GROQ_API_KEY" in w for w in r.warnings)


def t_no_hardcoded_key():
    for name in ["app.py", "recommender.py", ".env.example", ".streamlit/secrets.toml.example"]:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert not re.search(r"gsk_[A-Za-z0-9]{10,}", text), name


CASES = [
    ("Sample CSV loads (>=150 rows, all columns)", t_sample_valid),
    ("Empty file -> clear error", t_empty_file),
    ("Wrong columns -> clear error", t_wrong_columns),
    ("Header-only file -> clear error", t_header_only),
    ("Favourite matching: exact, case-insensitive and typo", t_favourite_exact_and_typo),
    ("EDGE: favourite not in catalogue is reported, not guessed", t_favourite_not_in_catalogue),
    ("Language filter respected", t_language_filter),
    ("Exclude watched (+ favourites) respected", t_exclude_watched_and_favourites),
    ("No-match case says so (no filler titles)", t_no_match_is_honest),
    ("Fewer than 3 matches shown as-is with a note", t_fewer_than_three_not_padded),
    ("Hallucinated / outside titles from AI are dropped", t_hallucinated_ids_dropped),
    ("Invalid AI output -> warning + pandas fallback", t_invalid_json_falls_back),
    ("Code-fenced JSON is parsed", t_code_fenced_json_parses),
    ("API error (429) -> clear warning, app keeps working", t_api_error_handled),
    ("Genres invented by AI are filtered out", t_unknown_genre_from_ai_filtered),
    ("EDGE: unusual mood word handled honestly", t_unusual_mood_word),
    ("Genre consistency of 5 recommendations (pandas)", t_genre_consistency_top5),
    ("Missing API key -> app still works, says so", t_no_api_key_still_works),
    ("No hard-coded / committed API key", t_no_hardcoded_key),
]

if __name__ == "__main__":
    rows, failed = [], 0
    for i, (name, fn) in enumerate(CASES, 1):
        try:
            fn(); verdict, detail = "PASS", ""
        except Exception as exc:  # noqa: BLE001
            verdict, detail, failed = "FAIL", f"{type(exc).__name__}: {exc}", failed + 1
        rows.append(f"| {i} | {name} | {verdict} | {detail} |")
        print(f"{verdict}  {name} {detail}")
    body = (f"### Offline logic tests (stubbed LLM) - run {date.today().isoformat()}\n\n"
            "| # | Test | Result | Notes |\n|---|------|--------|-------|\n" + "\n".join(rows)
            + f"\n\n**{len(CASES) - failed}/{len(CASES)} passed.** These check pandas logic, validation and error handling; "
              "they do not judge model quality (see the live section below).")
    update_section("offline", body)
    raise SystemExit(1 if failed else 0)
