# Test log - Movie Recommendation Assistant (AI-09)

Sections between the HTML comment markers are written automatically:
- `python tests/run_tests.py` -> offline logic tests (no key needed)
- `python tests/run_live_tests.py --version v2` -> 13 live inputs against the real Groq model
- `python tests/run_live_tests.py --compare` -> v1 vs v2 on the same 13 inputs (the ONE prompt change)

<!-- BEGIN offline -->
### Offline logic tests (stubbed LLM) - run 2026-12-15

| # | Test | Result | Notes |
|---|------|--------|-------|
| 1 | Sample CSV loads (>=150 rows, all columns) | PASS |  |
| 2 | Empty file -> clear error | PASS |  |
| 3 | Wrong columns -> clear error | PASS |  |
| 4 | Header-only file -> clear error | PASS |  |
| 5 | Favourite matching: exact, case-insensitive and typo | PASS |  |
| 6 | EDGE: favourite not in catalogue is reported, not guessed | PASS |  |
| 7 | Language filter respected | PASS |  |
| 8 | Exclude watched (+ favourites) respected | PASS |  |
| 9 | No-match case says so (no filler titles) | PASS |  |
| 10 | Fewer than 3 matches shown as-is with a note | PASS |  |
| 11 | Hallucinated / outside titles from AI are dropped | PASS |  |
| 12 | Invalid AI output -> warning + pandas fallback | PASS |  |
| 13 | Code-fenced JSON is parsed | PASS |  |
| 14 | API error (429) -> clear warning, app keeps working | PASS |  |
| 15 | Genres invented by AI are filtered out | PASS |  |
| 16 | EDGE: unusual mood word handled honestly | PASS |  |
| 17 | Genre consistency of 5 recommendations (pandas) | PASS |  |
| 18 | Missing API key -> app still works, says so | PASS |  |
| 19 | No hard-coded / committed API key | PASS |  |

**19/19 passed.** These check pandas logic, validation and error handling; they do not judge model quality (see the live section below).
<!-- END offline -->

<!-- BEGIN live-v1 -->
(live tests not run yet - needs GROQ_API_KEY)
<!-- END live-v1 -->

<!-- BEGIN live-v2 -->
(live tests not run yet - needs GROQ_API_KEY)
<!-- END live-v2 -->

<!-- BEGIN compare -->
(prompt comparison not run yet - needs GROQ_API_KEY)
<!-- END compare -->
