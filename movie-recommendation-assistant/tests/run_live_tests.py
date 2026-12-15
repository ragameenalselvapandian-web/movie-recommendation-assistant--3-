"""Live tests against the real Groq model (needs GROQ_API_KEY in .env or the environment).

  python tests/run_live_tests.py --version v2     # run the 13 inputs with one prompt version
  python tests/run_live_tests.py --compare        # run v1 and v2 on the same inputs and compare

Results are written into test-log.md (the ONE prompt change = v1 -> v2, see prompts/)."""
import argparse
import os
import time
from datetime import date

from dotenv import load_dotenv

from _common import ROOT, rec, update_section

load_dotenv(ROOT / ".env")
DF = rec.load_catalogue(rec.SAMPLE_CSV)
MODEL = os.getenv("GROQ_MODEL", rec.DEFAULT_MODEL)

# name, favourites, mood, languages, exclude_watched, watched, expectation
CASES = [
    ("Feel-good + 2 Hindi favourites", "3 Idiots, Queen", "feel-good", [], False, "", "recs"),
    ("Thrilling, Tamil only", "Kaithi, Vikram", "thrilling", ["Tamil"], False, "", "recs"),
    ("Romantic + La La Land", "La La Land", "romantic", [], False, "", "recs"),
    ("EDGE: favourite not in catalogue", "Avengers: Endgame", "adventurous", [], False, "", "recs"),
    ("EDGE: unusual mood word + known favourite", "Inception", "zxqv", [], False, "", "recs"),
    ("EDGE: unusual mood word, no favourites", "", "zxqv", [], False, "", "no_match"),
    ("No match: French + horror", "", "scary", ["French"], False, "", "no_match"),
    ("Fewer than 3: French + comedy", "", "funny", ["French"], False, "", "few"),
    ("Exclude watched titles", "Dangal", "feel-good", ["Hindi"], True, "3 Idiots, Queen", "recs"),
    ("Scary mood + Tumbbad", "Tumbbad", "scary", [], False, "", "recs"),
    ("Inspiring + sports biopics", "Soorarai Pottru, Jersey", "inspiring", [], False, "", "recs"),
    ("Mind-bending + Inception", "Inception", "mind-bending", [], False, "", "recs"),
    ("Family fun + Toy Story", "Toy Story", "family fun", [], False, "", "recs"),
]


def run_case(client, version, case):
    name, favs, mood, langs, excl, watched, expect = case
    start = time.time()
    res = rec.recommend(DF, favs, mood, langs, excl, watched, client, model=MODEL, prompt_version=version)
    problems = []
    titles = {r["title"] for r in res.recs}
    if expect == "recs" and not res.recs:
        problems.append("expected recommendations, got none")
    if expect == "no_match" and res.recs:
        problems.append("expected honest no-match, but titles were shown")
    if expect == "few" and not (1 <= len(res.recs) < 3):
        problems.append(f"expected 1-2 results, got {len(res.recs)}")
    if res.recs and not set(r["movie_id"] for r in res.recs) <= set(DF["movie_id"]):
        problems.append("title outside catalogue")
    if excl and titles & set(res.watched_matched["title"]):
        problems.append("a watched title was recommended")
    if res.recs and res.consistency is not None and res.consistency < 0.8:
        problems.append(f"low genre consistency ({res.consistency:.0%})")
    if expect == "recs" and res.recs and not any(r["ai"] for r in res.recs):
        problems.append("AI notes missing (" + "; ".join(res.warnings) + ")")
    # metric targeted by the prompt change: does the 'why' note name a matched favourite?
    ai = [r for r in res.recs if r["ai"]]
    fav_titles = [t.lower() for t in res.fav_matched["title"]] if not res.fav_matched.empty else []
    names_fav = (sum(any(t in r["why"].lower() for t in fav_titles) for r in ai) / len(ai)) if (ai and fav_titles) else None
    return {"name": name, "pass": not problems, "problems": problems, "n": len(res.recs),
            "dropped": len(res.dropped_ids), "consistency": res.consistency, "names_fav": names_fav,
            "secs": time.time() - start}


def run_all(client, version):
    return [run_case(client, version, c) for c in CASES]


def fmt_pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def table(results):
    rows = ["| # | Input | Result | Recs | Genre consistency | 'Why' names a favourite | Dropped AI ids | Notes |",
            "|---|-------|--------|------|-------------------|-------------------------|----------------|-------|"]
    for i, r in enumerate(results, 1):
        rows.append(f"| {i} | {r['name']} | {'PASS' if r['pass'] else 'FAIL'} | {r['n']} | {fmt_pct(r['consistency'])} | "
                    f"{fmt_pct(r['names_fav'])} | {r['dropped']} | {'; '.join(r['problems'])} |")
    return "\n".join(rows)


def summary(results):
    vals = [r["names_fav"] for r in results if r["names_fav"] is not None]
    return {"passed": sum(r["pass"] for r in results), "total": len(results),
            "names_fav": sum(vals) / len(vals) if vals else None,
            "dropped": sum(r["dropped"] for r in results)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v2", choices=["v1", "v2"])
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    client = rec.get_client(os.getenv("GROQ_API_KEY"))
    if client is None:
        raise SystemExit("GROQ_API_KEY is not set (put it in .env). Live tests need the real API.")
    today = date.today().isoformat()
    versions = ["v1", "v2"] if args.compare else [args.version]
    summaries = {}
    for v in versions:
        results = run_all(client, v)
        s = summaries[v] = summary(results)
        update_section(f"live-{v}", f"### Live tests - prompt {v}, model `{MODEL}` - run {today}\n\n{table(results)}\n\n"
                       f"**{s['passed']}/{s['total']} passed.**")
        print(f"{v}: {s['passed']}/{s['total']} passed; 'why' names favourite = {fmt_pct(s['names_fav'])}")
    if args.compare:
        a, b = summaries["v1"], summaries["v2"]
        if a["names_fav"] is None or b["names_fav"] is None:
            verdict = "Could not measure the target metric (no AI notes were produced)."
        elif b["names_fav"] > a["names_fav"] + 0.05:
            verdict = "v2 **helped** on the targeted metric."
        elif b["names_fav"] < a["names_fav"] - 0.05:
            verdict = "v2 **made it worse** on the targeted metric - keep v1."
        else:
            verdict = "v2 made **no meaningful difference** on the targeted metric."
        body = (f"### Prompt change: v1 -> v2 (model `{MODEL}`, {today})\n\n"
                "**Change:** v2 adds one rule - the 'why you may like it' note must name a matched favourite by exact title "
                "(or say none matched).\n\n| Metric | v1 | v2 |\n|---|---|---|\n"
                f"| Tests passed | {a['passed']}/{a['total']} | {b['passed']}/{b['total']} |\n"
                f"| 'Why' note names a favourite (avg over cases with favourites) | {fmt_pct(a['names_fav'])} | {fmt_pct(b['names_fav'])} |\n"
                f"| AI ids dropped as not-in-shortlist | {a['dropped']} | {b['dropped']} |\n\n**Verdict:** {verdict} "
                "(LLM output varies run to run; with 13 inputs this is indicative, not statistically conclusive.)")
        update_section("compare", body)
        print(verdict)


if __name__ == "__main__":
    main()
