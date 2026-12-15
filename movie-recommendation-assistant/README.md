# 🎬 Movie Recommendation Assistant (AI-09)

A Streamlit app that recommends movies **only from an uploaded CSV catalogue**, based on the user's mood and past favourites.
pandas shortlists the candidates; a Groq-hosted LLM maps the mood to genres, ranks the shortlist and explains each pick.

**Live app:** `<paste your Streamlit Community Cloud link here after deploying>`

## 1. Problem and dataset source
Choosing what to watch is slow. The user names movies they liked plus a mood ("feel-good", "thrilling"…) and gets the top 5 picks with a one-line reason and a "why you may like it" note.

`data/movies.csv` is a **synthetic sample catalogue of 161 rows** (11 languages: Tamil, Hindi, English, Telugu, Malayalam, Kannada, Korean, French, Japanese, Italian, Spanish). Titles are real films, but the one-line plots were written for this project (spoiler-free) and the ratings are approximate - they are sample data, not an official source.
Columns: `movie_id, title, language, genres (pipe-separated), year, rating, plot`. Any CSV with these columns can be uploaded.

## 2. AI workflow and prompts
```
CSV upload ──► pandas validation ──► match favourites (exact / substring / fuzzy)
                                     │
mood text ──► [Groq LLM #1: mood → genres JSON, restricted to genres in the CSV]
                                     │   (keyword fallback if AI fails / key missing)
                                     ▼
              pandas shortlist: genre + language overlap, excludes favourites & watched (max 15 rows)
                                     ▼
              [Groq LLM #2: rank + one-line reason + "why you may like it" JSON]
                                     ▼
   validate: every movie_id must be in the shortlist (anything else is dropped) ──► top-5 poster cards
```
| Prompt file | Purpose |
|---|---|
| `prompts/mood_to_genres.txt` | Mood → JSON list of genres, only from the catalogue's genre list |
| `prompts/rank_and_explain_v1.txt` | Baseline ranking + reasons prompt |
| `prompts/rank_and_explain_v2.txt` | v1 + the single prompt change (see §5). **Default.** |

**Rules enforced in code (not just in the prompt):** titles/years/ratings shown come from the CSV row looked up by `movie_id`, never from LLM text; hallucinated ids are discarded; fewer than 3 matches are shown as-is with a note; counts/filters/averages are computed with pandas; only the shortlist rows and needed columns are sent to the model (never the whole CSV).

## 3. Model used
Groq API, model **`openai/gpt-oss-20b`** (override with the `GROQ_MODEL` env var if Groq retires or renames it), temperature 0.2, JSON mode.

## 4. Test results (pass / fail)
Full details: [`test-log.md`](test-log.md).

* **Offline logic tests - 19/19 passed** (`python tests/run_tests.py`; stubbed LLM; covers CSV validation, empty/wrong file, favourite not in catalogue, unusual mood word, language filter, exclude-watched, no-match, fewer-than-3, hallucinated ids, invalid AI JSON, API error, missing key, no hard-coded key).
* **Live model tests - 13 inputs:** run `python tests/run_live_tests.py --version v2` and paste/keep the table it writes into `test-log.md`.
  Result: `<fill in: X/13 passed>`

## 5. Improvement and re-test (the ONE prompt change)
**Change (v1 → v2):** v2 adds one rule - the "why you may like it" note must name a matched favourite by exact title and the shared genre/theme (or say that none matched) instead of vague text.
**Re-test:** `python tests/run_live_tests.py --compare` runs the same 13 inputs on both prompts and writes a comparison table plus an automatic verdict into `test-log.md`.
Result: `<fill in honestly after running: did v2 help, make no difference, or hurt?>`

## 6. Responsible AI checks
* **Catalogue-only:** every recommendation is validated against the shortlisted rows; outside titles are dropped and the number dropped is shown in the UI.
* **Honest no-match:** zero matches → a clear message; 1-2 matches → shown with "that is all I found"; never padded.
* **No spoilers:** the model is told to use only the CSV plot summary; the CSV plots are spoiler-free one-liners.
* **Genre consistency:** the UI shows a pandas-computed % of picks that share a target genre; test-log records checks on 5 recommendations.
* **No personal data:** the sample CSV is public film metadata; the app stores nothing and the favourites text is sent to the API only as part of the prompt.
* **Secrets:** `GROQ_API_KEY` is read from `st.secrets` or `.env`; both are git-ignored.

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then paste your key from https://console.groq.com/keys
streamlit run app.py
```
The app also works **without** a key (keyword mood mapping + pandas ranking, with a visible warning), so you can verify the UI first.

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo (`.env` is git-ignored - never commit a key).
2. share.streamlit.io → **New app** → pick the repo, branch, main file `app.py`.
3. **Advanced settings → Secrets**, paste: `GROQ_API_KEY = "your_key"`.
4. Deploy, open the link, confirm it runs end-to-end on the sample CSV, then put the link at the top of this README.

## Project layout
```
app.py              Streamlit UI (upload, preview, form, poster cards)
recommender.py      pandas + Groq logic (testable without Streamlit)
prompts/            all prompts used
data/movies.csv     sample catalogue (161 rows)
tests/              run_tests.py (offline), run_live_tests.py (real API)
test-log.md         pass/fail log (+ prompt comparison)
.env.example        template, no secrets
```
