"""Measure retrieval quality: hit-rate@k over a small hand-labelled question set.

For each question, the known correct source document is checked against the
top-k chunks returned by the FAISS retriever (no LLM call — this evaluates
the retriever in isolation).

Run:
    python tests/evaluate_retrieval.py

Edit TEST_CASES below so `expected_source` matches the actual filenames you
dropped into data/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rag_chain import load_vectorstore, TOP_K  # noqa: E402

# (question, expected source filename)
TEST_CASES = [
    ("What two behavioral signal types are fused to predict employee retention intent?",
     "BA_paper.docx"),
    ("What percentage of employees globally report being engaged at work?",
     "BA_paper.docx"),
    ("What is the estimated annual global productivity loss from employee disengagement?",
     "BA_paper.docx"),
    ("What reactive, self-reported methods do existing HR approaches rely on?",
     "BA_paper.docx"),
    ("What anomaly detection models are used to detect pump-and-dump manipulation on the NSE?",
     "RFA_PROJECT 3.docx"),
    ("What data source provides the OHLCV stock data for the fraud surveillance study?",
     "RFA_PROJECT 3.docx"),
    ("How many NSE-listed companies were analyzed for pump-and-dump detection?",
     "RFA_PROJECT 3.docx"),
    ("What hit rate did the Price Anomaly Score achieve against SEBI-confirmed events?",
     "RFA_PROJECT 3.docx"),
    ("What messaging pipeline is used to stream data for hashtag trend detection?",
     "RTA_FINAL_REPORT_1143_1190 (1).docx"),
    ("What social media platform's data is ingested for real-time hashtag trend detection?",
     "RTA_FINAL_REPORT_1143_1190 (1).docx"),
]


def evaluate() -> list[dict]:
    vectorstore = load_vectorstore()
    rows = []

    for question, expected_source in TEST_CASES:
        results = vectorstore.similarity_search(question, k=TOP_K)
        retrieved_sources = [d.metadata.get("source_filename") for d in results]
        hit = expected_source in retrieved_sources
        rows.append(
            {
                "question": question,
                "expected_source": expected_source,
                "retrieved_sources": retrieved_sources,
                "hit": hit,
            }
        )

    return rows


def print_report(rows: list[dict]) -> None:
    q_width = max(len(r["question"]) for r in rows)
    src_width = max(len(r["expected_source"]) for r in rows)

    header = f"{'Question':<{q_width}}  {'Expected Source':<{src_width}}  Hit"
    print(header)
    print("-" * len(header))
    for r in rows:
        mark = "HIT" if r["hit"] else "MISS"
        print(f"{r['question']:<{q_width}}  {r['expected_source']:<{src_width}}  {mark}")

    hits = sum(r["hit"] for r in rows)
    total = len(rows)
    print("-" * len(header))
    print(f"Hit-rate@{TOP_K}: {hits}/{total} ({hits / total:.0%})")


if __name__ == "__main__":
    print_report(evaluate())
