"""Dashboard: corpus composition and live retrieval evaluation.

Run via the main app (streamlit run src/app.py) — this page is picked up
automatically from Streamlit's multipage sidebar navigation.
"""

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR.parent / "tests"))

from rag_chain import INDEX_DIR, TOP_K, load_vectorstore  # noqa: E402
from evaluate_retrieval import TEST_CASES  # noqa: E402

# Single sequential hue for magnitude bars (blue, step 450 of the reference ramp).
BAR_COLOR = "#2a78d6"
GOOD_COLOR = "#0ca30c"
CRITICAL_COLOR = "#d03b3b"

st.set_page_config(page_title="Dashboard - Research Knowledge Assistant", page_icon="📊")
st.title("📊 Dashboard")
st.caption("Corpus composition and a live retrieval-quality check for the indexed documents.")


@st.cache_resource
def get_vectorstore():
    return load_vectorstore()


def load_manifest() -> dict | None:
    manifest_path = INDEX_DIR / "corpus_manifest.json"
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


manifest = load_manifest()
if manifest is None:
    st.error(f"No corpus manifest found at {INDEX_DIR}. Run `python src/ingest.py` first.")
    st.stop()

# --- Corpus overview ---------------------------------------------------
col1, col2, col3 = st.columns(3)
col1.metric("Documents", manifest["total_documents"])
col2.metric("Chunks", manifest["total_chunks"])
col3.metric("Embedding dimension", "384")

st.caption(
    f"Embedding model: `{manifest['embedding_model']}` · "
    f"chunk size {manifest['chunk_size']} / overlap {manifest['chunk_overlap']} · "
    f"built {manifest['built_at'][:19].replace('T', ' ')} UTC"
)

st.subheader("Chunks per document")
doc_df = pd.DataFrame(manifest["documents"]).sort_values("chunks", ascending=True)

chart = (
    alt.Chart(doc_df)
    .mark_bar(color=BAR_COLOR, cornerRadiusEnd=4, size=20)
    .encode(
        x=alt.X("chunks:Q", title="Chunks"),
        y=alt.Y("filename:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        tooltip=[
            alt.Tooltip("filename:N", title="Document"),
            alt.Tooltip("chunks:Q", title="Chunks"),
            alt.Tooltip("characters:Q", title="Characters", format=","),
        ],
    )
)
labels = chart.mark_text(align="left", dx=4, color="#898781").encode(text="chunks:Q")
st.altair_chart((chart + labels).properties(height=alt.Step(40)), use_container_width=True)

with st.expander("Document details"):
    st.dataframe(
        doc_df.sort_values("chunks", ascending=False).rename(
            columns={"filename": "Document", "chunks": "Chunks", "characters": "Characters"}
        ),
        hide_index=True,
        use_container_width=True,
    )

# --- Retrieval evaluation ------------------------------------------------
st.subheader("Retrieval evaluation")
st.caption(
    f"Runs the {len(TEST_CASES)} hand-labelled questions from "
    f"`tests/evaluate_retrieval.py` against the retriever (no LLM call) and "
    f"checks whether the correct source appears in the top-{TOP_K} results."
)

vectorstore = get_vectorstore()
rows = []
for question, expected_source in TEST_CASES:
    results = vectorstore.similarity_search(question, k=TOP_K)
    retrieved_sources = [d.metadata.get("source_filename") for d in results]
    hit = expected_source in retrieved_sources
    rows.append(
        {
            "Result": "✅ HIT" if hit else "❌ MISS",
            "Question": question,
            "Expected source": expected_source,
            "_hit": hit,
        }
    )

eval_df = pd.DataFrame(rows)
hit_rate = eval_df["_hit"].mean()

st.metric(f"Hit-rate@{TOP_K}", f"{hit_rate:.0%}", f"{eval_df['_hit'].sum()}/{len(eval_df)} questions")

styled = eval_df.drop(columns="_hit").style.map(
    lambda v: f"color: {GOOD_COLOR}" if "HIT" in v else f"color: {CRITICAL_COLOR}",
    subset=["Result"],
)
st.dataframe(
    styled,
    hide_index=True,
    use_container_width=True,
    column_config={
        "Result": st.column_config.Column(width="small"),
        "Question": st.column_config.Column(width="large"),
        "Expected source": st.column_config.Column(width="medium"),
    },
)
