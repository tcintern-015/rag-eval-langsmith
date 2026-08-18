"""
eval.py -- LLM Evaluation with LangSmith (AI Engineering Track)

Simple, single-file version:
1. A small RAG-style agent (baseline vs improved retrieval).
2. A 15-case test dataset.
3. 3 metrics: correctness, groundedness, tool_selection.
4. Run it, see before vs after.

Run: python eval.py
"""

import re
import json

# ---------------------------------------------------------------
# 1. Knowledge base the agent searches
# ---------------------------------------------------------------
DOCS = [
    "LangGraph represents an app as a StateGraph, made of nodes and edges over a shared state.",
    "LangGraph checkpointing uses MemorySaver to persist state by thread_id, so sessions resume later.",
    "LangSmith tracing records each run as a trace made of nested spans, grouped into projects.",
    "LangSmith evaluation runs a dataset of input/output examples through evaluators like correctness or groundedness.",
    "In RAG, documents are split into chunks and embedded, then top_k similar chunks are retrieved for a query.",
    "Prompt engineering means writing a clear system prompt, few-shot examples, and tuning temperature.",
    "An agent picks which tool to call based on the question and the tool's description.",
]

STOPWORDS = {"the", "a", "an", "is", "are", "of", "in", "to", "and", "for",
             "what", "how", "does", "do", "which", "will", "if", "my", "this"}


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if w not in STOPWORDS and len(w) > 2}


# ---------------------------------------------------------------
# 2. Agent: retrieve + answer (baseline vs improved settings)
# ---------------------------------------------------------------
def run_agent(question, top_k=1, use_gate=False):
    q_tokens = tokenize(question)

    # score each doc by word overlap
    scored = sorted(
        DOCS, key=lambda d: len(q_tokens & tokenize(d)) / max(len(q_tokens | tokenize(d)), 1),
        reverse=True,
    )
    best_score = len(q_tokens & tokenize(scored[0])) / max(len(q_tokens | tokenize(scored[0])), 1)

    # improved version: refuse to answer if nothing relevant was found
    if use_gate and best_score < 0.15:
        return {"output": "I don't have information about that.", "tool_used": "none", "context": []}

    context = scored[:top_k]
    return {"output": " ".join(context), "tool_used": "kb_search", "context": context}


# ---------------------------------------------------------------
# 3. Test dataset (15 cases)
# ---------------------------------------------------------------
DATASET = [
    {"q": "What is LangGraph's StateGraph used for?", "facts": ["StateGraph", "state"], "tool": "kb_search"},
    {"q": "What does MemorySaver do?", "facts": ["thread_id", "persist"], "tool": "kb_search"},
    {"q": "What is a LangSmith trace made of?", "facts": ["spans", "trace"], "tool": "kb_search"},
    {"q": "What does top_k control?", "facts": ["top_k", "chunks"], "tool": "kb_search"},
    {"q": "What is prompt engineering?", "facts": ["system prompt", "few-shot"], "tool": "kb_search"},
    {"q": "How do checkpoints and traces both help debugging?", "facts": ["thread_id", "spans"], "tool": "kb_search"},
    {"q": "How does chunking relate to prompt engineering?", "facts": ["chunks", "few-shot"], "tool": "kb_search"},
    {"q": "How does an agent decide which tool to use?", "facts": ["tool", "description"], "tool": "kb_search"},
    {"q": "What is the capital of France?", "facts": ["don't have information"], "tool": "none"},
    {"q": "Who won the 2022 World Cup?", "facts": ["don't have information"], "tool": "none"},
    {"q": "What is LangSmith's Enterprise pricing?", "facts": ["don't have information"], "tool": "none"},
    {"q": "What version was add_messages introduced in?", "facts": ["don't have information"], "tool": "none"},
    {"q": "Does LangChain support GPU embeddings out of the box?", "facts": ["don't have information"], "tool": "none"},
    {"q": "What's the max thread_id length allowed?", "facts": ["don't have information"], "tool": "none"},
    {"q": "Will my LangSmith dataset auto-update from live chats?", "facts": ["don't have information"], "tool": "none"},
]


# ---------------------------------------------------------------
# 4. Metrics: correctness, groundedness, tool_selection
# ---------------------------------------------------------------
def correctness(output, facts):
    hits = [f for f in facts if f.lower() in output.lower()]
    return len(hits) / len(facts)


def groundedness(output, context):
    if "don't have information" in output.lower():
        return 1.0
    ctx_tokens = tokenize(" ".join(context))
    out_tokens = tokenize(output)
    if not out_tokens:
        return 0.0
    return len(out_tokens & ctx_tokens) / len(out_tokens)


def tool_selection(actual_tool, expected_tool):
    return 1.0 if actual_tool == expected_tool else 0.0


# ---------------------------------------------------------------
# 5. Run eval for a config, print averages
# ---------------------------------------------------------------
def evaluate(top_k, use_gate, label):
    scores = {"correctness": [], "groundedness": [], "tool_selection": []}
    rows = []
    for case in DATASET:
        result = run_agent(case["q"], top_k=top_k, use_gate=use_gate)
        c = correctness(result["output"], case["facts"])
        g = groundedness(result["output"], result["context"])
        t = tool_selection(result["tool_used"], case["tool"])
        scores["correctness"].append(c)
        scores["groundedness"].append(g)
        scores["tool_selection"].append(t)
        rows.append({"q": case["q"], "output": result["output"], "correctness": c})

    print(f"\n--- {label} ---")
    for k, v in scores.items():
        print(f"{k}: {sum(v)/len(v):.2f}")

    print("Failures (correctness < 0.5):")
    for r in rows:
        if r["correctness"] < 0.5:
            print(f"  Q: {r['q']}\n  A: {r['output'][:80]}")

    return {k: round(sum(v) / len(v), 2) for k, v in scores.items()}


if __name__ == "__main__":
    before = evaluate(top_k=1, use_gate=False, label="BEFORE (baseline)")
    after = evaluate(top_k=3, use_gate=True, label="AFTER (improved)")

    print("\n--- BEFORE vs AFTER ---")
    for k in before:
        print(f"{k}: {before[k]} -> {after[k]}")
