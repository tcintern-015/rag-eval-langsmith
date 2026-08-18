# rag-eval-langsmith

Today's task: evaluate an existing RAG agent (LangSmith style), not build a new one.

## What's here

One file — `eval.py`:
- A small knowledge-base search agent (baseline vs improved settings)
- 15 test cases
- 3 metrics: correctness, groundedness, tool_selection
- Before vs after comparison

Run: `python eval.py`

## Dataset (15 cases)
- 8 directly answerable / multi-document questions
- 4 "no answer available" questions
- 3 hallucination-prone edge cases

## Metrics
- **correctness** — do the expected facts show up in the output?
- **groundedness** — does the output actually match the retrieved context?
- **tool_selection** — did it use the right tool (or correctly use none)?

## Results

| Metric | Before | After |
|---|---|---|
| correctness | 0.43 | 0.77 |
| groundedness | 1.00 | 1.00 |
| tool_selection | 0.53 | 0.80 |

## Issues found (before)
1. The agent answered every question, even when the knowledge base had nothing relevant — hallucinated on things like "capital of France" by pulling a random unrelated line and presenting it as the answer.
2. `top_k=1` meant multi-fact answers came back incomplete.
3. No "I don't know" handling at all.

## Improvement made
- Raised `top_k` from 1 to 3
- Added a relevance check — if the best match is weak, it says "I don't have information" instead of guessing

## After improvement
- correctness: 0.43 → 0.77
- tool_selection: 0.53 → 0.80
- Introduced 3 new small misses (a few valid questions got rejected by the threshold too) — the threshold still needs tuning

## Files
- `eval.py` — everything in one file
- `README.md`
