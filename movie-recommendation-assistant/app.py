"""Movie Recommendation Assistant - Streamlit UI (AI-09)."""
import html
import io
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import recommender as rec

load_dotenv()
st.set_page_config(page_title="Movie Recommendation Assistant", page_icon="🎬", layout="wide")

MODEL = os.getenv("GROQ_MODEL", rec.DEFAULT_MODEL)
PROMPT_VERSION = os.getenv("PROMPT_VERSION", rec.DEFAULT_PROMPT_VERSION)

GRADIENTS = {
    "Action": ("#b91c1c", "#f97316"), "Adventure": ("#0f766e", "#65a30d"), "Animation": ("#7c3aed", "#ec4899"),
    "Biography": ("#334155", "#64748b"), "Comedy": ("#ca8a04", "#f59e0b"), "Crime": ("#1f2937", "#7f1d1d"),
    "Drama": ("#1d4ed8", "#6366f1"), "Family": ("#0ea5e9", "#22c55e"), "Fantasy": ("#6d28d9", "#0ea5e9"),
    "History": ("#78350f", "#b45309"), "Horror": ("#111827", "#7f1d1d"), "Musical": ("#be185d", "#f59e0b"),
    "Mystery": ("#312e81", "#0f766e"), "Romance": ("#be123c", "#fb7185"), "Sci-Fi": ("#0c4a6e", "#7c3aed"),
    "Sport": ("#15803d", "#0ea5e9"), "Thriller": ("#1e293b", "#dc2626"), "War": ("#3f3f46", "#78716c"),
}
DEFAULT_GRADIENT = ("#374151", "#6b7280")

st.markdown(
    """
<style>
.card{border-radius:14px;overflow:hidden;border:1px solid rgba(128,128,128,.3);background:rgba(128,128,128,.07);height:100%;margin-bottom:14px}
.poster{padding:16px;color:#fff;min-height:130px;display:flex;flex-direction:column;justify-content:flex-end}
.poster .rank{font-size:.75rem;letter-spacing:.08em;opacity:.85;text-transform:uppercase}
.poster h3{margin:2px 0 4px 0;font-size:1.15rem;line-height:1.2;color:#fff}
.poster .meta{font-size:.82rem;opacity:.92}
.cbody{padding:12px 16px 16px 16px}
.chips span{display:inline-block;font-size:.72rem;padding:2px 8px;border-radius:999px;border:1px solid rgba(128,128,128,.5);margin:0 4px 6px 0}
.reason{font-weight:600;margin:4px 0}
.why{font-size:.88rem;opacity:.85}
.tag{font-size:.7rem;opacity:.6;margin-top:6px}
</style>
""",
    unsafe_allow_html=True,
)


def get_api_key():
    try:
        key = st.secrets["GROQ_API_KEY"]
        if key:
            return str(key)
    except Exception:  # no secrets file / key not set
        pass
    return os.getenv("GROQ_API_KEY")


def card_html(rank: int, r: dict) -> str:
    c1, c2 = GRADIENTS.get(r["genres"][0] if r["genres"] else "", DEFAULT_GRADIENT)
    year = r["year"] if r["year"] is not None else "n/a"
    rating = f"⭐ {r['rating']:.1f}/10" if r["rating"] is not None else "⭐ n/a"
    chips = "".join(f"<span>{html.escape(g)}</span>" for g in r["genres"])
    reason = html.escape(r["reason"]) if r["reason"] else ""
    why = html.escape(r["why"]) if r["why"] else ""
    tag = "AI-written note" if r["ai"] else "Ranked by pandas (no AI note)"
    return (
        f'<div class="card"><div class="poster" style="background:linear-gradient(135deg,{c1},{c2})">'
        f'<div class="rank">#{rank} · {html.escape(r["language"])}</div>'
        f'<h3>{html.escape(r["title"])}</h3><div class="meta">{year} · {rating}</div></div>'
        f'<div class="cbody"><div class="chips">{chips}</div>'
        f'<div class="reason">{reason}</div>'
        + (f'<div class="why">💡 {why}</div>' if why else "")
        + f'<div class="tag">{tag}</div></div></div>'
    )


@st.cache_data(show_spinner=False)
def load_uploaded(data: bytes) -> pd.DataFrame:
    return rec.load_catalogue(io.BytesIO(data))


@st.cache_data(show_spinner=False)
def load_sample(path: str) -> pd.DataFrame:
    return rec.load_catalogue(path)


# ------------------------------------------------------------------ sidebar
api_key = get_api_key()
with st.sidebar:
    st.header("1 · Catalogue")
    uploaded = st.file_uploader("Upload movies.csv", type=["csv"])
    use_sample = st.checkbox("Use bundled sample (data/movies.csv)", value=True, disabled=uploaded is not None)
    st.divider()
    st.caption(f"Model: `{MODEL}`  \nPrompt version: `{PROMPT_VERSION}`")
    if api_key:
        st.success("GROQ_API_KEY found")
    else:
        st.warning("GROQ_API_KEY not found - AI is off (keyword fallback only). Add it to .env or Streamlit secrets.")

st.title("🎬 Movie Recommendation Assistant")
st.caption("Tell me a mood and a few movies you loved. Every recommendation comes from your catalogue only.")

# ------------------------------------------------------------------ load catalogue
df = None
try:
    if uploaded is not None:
        df = load_uploaded(uploaded.getvalue())
    elif use_sample:
        df = load_sample(str(rec.SAMPLE_CSV))
except rec.CatalogueError as exc:
    st.error(f"❌ {exc}")
    st.stop()

if df is None:
    st.info("⬅️ Upload a movies CSV (columns: " + ", ".join(rec.REQUIRED_COLUMNS) + ") or tick the bundled sample.")
    st.stop()

st.subheader("Catalogue preview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Movies", len(df))
m2.metric("Languages", df["language"].nunique())
m3.metric("Years", f"{int(df['year'].min())}–{int(df['year'].max())}" if df["year"].notna().any() else "n/a")
m4.metric("Average rating", f"{df['rating'].mean():.2f}" if df["rating"].notna().any() else "n/a")
st.dataframe(df.drop(columns=["genre_list"]), height=240)

# ------------------------------------------------------------------ inputs
st.subheader("2 · What are you in the mood for?")
with st.form("prefs"):
    left, right = st.columns(2)
    favourites = left.text_area("Movies you've liked (comma or new-line separated)", height=100,
                                placeholder="3 Idiots, Queen, Zindagi Na Milegi Dobara")
    mood = right.text_input("Mood", placeholder="feel-good, thrilling, romantic, inspiring …")
    languages = right.multiselect("Language filter (optional)", rec.get_language_options(df))
    exclude_watched = left.checkbox("Exclude already-watched titles", value=False)
    watched = left.text_area("Already watched (used only if the box above is ticked)", height=70,
                             placeholder="Dangal, PK")
    submitted = right.form_submit_button("🎯 Recommend", type="primary")

if not submitted:
    st.stop()

# ------------------------------------------------------------------ run
client = None
if api_key:
    try:
        client = rec.get_client(api_key)
    except Exception as exc:  # e.g. groq package missing
        st.warning(f"Could not start the Groq client ({exc}). Continuing without AI.")

with st.spinner("Shortlisting with pandas and asking the AI to explain the picks…"):
    res = rec.recommend(df, favourites, mood, languages, exclude_watched, watched, client,
                        model=MODEL, prompt_version=PROMPT_VERSION)

for w in res.warnings:
    st.warning(w)
if res.fav_unmatched:
    st.info("Not in this catalogue (ignored): " + ", ".join(f"**{t}**" for t in res.fav_unmatched))
if res.watched_unmatched:
    st.info("Watched titles not in this catalogue (nothing to exclude): " + ", ".join(res.watched_unmatched))
for n in res.notes:
    st.info(n)

if res.status == "no_basis":
    st.warning("I have nothing to go on: no mood I could map to a genre, and none of your favourites are in this "
               "catalogue. Try a clearer mood word (e.g. 'feel-good') or a title that exists in the CSV.")
    st.stop()
if res.status == "no_match":
    st.warning("😕 No movie in the catalogue matches these filters. Try removing the language filter, "
               "using a broader mood, or un-ticking 'exclude already-watched'. I won't suggest titles from outside the catalogue.")
    st.stop()

if res.mood_genres:
    st.caption(f"Mood **{res.mood}** → genres: {', '.join(res.mood_genres)} (mapped by {res.mood_source})")
if not res.fav_matched.empty:
    st.caption("Matched favourites: " + ", ".join(res.fav_matched["title"]))

st.subheader(f"Top {len(res.recs)} for you")
for start in range(0, len(res.recs), 3):
    chunk = res.recs[start:start + 3]
    cols = st.columns(3)
    for col, (offset, r) in zip(cols, enumerate(chunk)):
        col.markdown(card_html(start + offset + 1, r), unsafe_allow_html=True)

if res.consistency is not None:
    st.caption(f"Genre consistency check (pandas): {res.consistency:.0%} of these picks share at least one of "
               f"your target genres ({', '.join(res.target_genres)}).")
if res.dropped_ids:
    st.caption(f"Safety check: {len(res.dropped_ids)} suggestion(s) from the AI were discarded because they were not in the shortlist.")

with st.expander(f"Shortlist sent to the AI ({len(res.shortlist)} candidates, computed with pandas)"):
    st.dataframe(res.shortlist[["movie_id", "title", "language", "genres", "year", "rating", "score"]])
