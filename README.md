# rag-eval-langsmith

Aaj ka kaam: apne RAG agent ko evaluate karna (LangSmith style), naa ke naya build karna.

## Kya bana

Ek hi file — `eval.py`:
- Chhota knowledge-base search agent (baseline vs improved settings)
- 15 test cases
- 3 metrics: correctness, groundedness, tool_selection
- Before vs after comparison

Run: `python eval.py`

## Dataset (15 cases)
- 8 answerable / multi-doc questions
- 4 "no answer available" questions
- 3 hallucination-prone edge cases

## Metrics
- **correctness** — expected facts output mein hain ya nahi
- **groundedness** — output retrieved context se match karta hai ya nahi
- **tool_selection** — sahi tool use hua ya nahi

## Results

| Metric | Before | After |
|---|---|---|
| correctness | 0.43 | 0.77 |
| groundedness | 1.00 | 1.00 |
| tool_selection | 0.53 | 0.80 |

## Issues mile (before)
1. Agent har sawal ka jawab de deta tha, chahe knowledge base mein info ho ya na ho (hallucination) — jaise "capital of France" pe bhi kb se random line utha ke jawab de diya.
2. `top_k=1` ki wajah se multi-fact answers incomplete aa rahe the.
3. Koi "I don't know" handling nahi thi.

## Improvement
- `top_k` 1 se 3 kiya
- Relevance check add ki — agar match weak ho to "I don't have information" bole, guess na kare

## After improvement
- correctness 0.43 → 0.77
- tool_selection 0.53 → 0.80
- 3 naye chhote misses aaye (kuch valid sawal bhi threshold se reject ho gaye) — threshold ko aur tune karna baaki hai

## Files
- `eval.py` — sab kuch isi mein
- `README.md`
