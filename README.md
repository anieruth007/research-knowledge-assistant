# Research Knowledge Assistant

A local Retrieval-Augmented Generation (RAG) system for asking natural-language
questions over my own research papers and project reports, with answers
grounded in — and cited back to — the source documents.

**Corpus:** my own research papers and project reports —
- *Multi-Modal Behavioral Analysis Framework for Employee Retention Intent Prediction*
  (facial expression analysis + Big Five personality fusion) — `BA_paper.docx`
- *Price and Volume Anomaly Detection for Pump-and-Dump Fraud Surveillance on NSE-Listed Stocks*
  — `RFA_PROJECT 3.docx`
- *Real-Time Hashtag Trend Detection Using Apache Kafka and NLP Pipeline* (project report)
  — `RTA_FINAL_REPORT_1143_1190 (1).docx`

## Architecture

```
 data/*.pdf, *.docx
        │
        ▼
 ┌─────────────────┐
 │   ingest.py      │  pypdf / python-docx  → raw text per file
 │                  │  RecursiveCharacterTextSplitter (800 / 120 overlap)
 │                  │  tag chunks: source_filename, chunk_id
 └────────┬─────────┘
          ▼
 HuggingFaceEmbeddings (all-MiniLM-L6-v2, CPU)
          ▼
 ┌─────────────────┐
 │  FAISS index      │  persisted to disk (faiss_index/)
 └────────┬─────────┘
          ▼
 ┌─────────────────┐        ┌───────────────────┐
 │  rag_chain.py     │──────▶│  Gemini (Chat)      │
 │  top-k=4 retrieve │       │  "answer only from  │
 │  + prompt template│◀──────│   this context"     │
 └────────┬─────────┘        └───────────────────┘
          ▼
 ┌─────────────────┐
 │   app.py          │  Streamlit chat UI
 │   (Streamlit)     │  answer + cited source chunks
 │                    │  sidebar: restrict to one document
 └─────────────────┘
```

Everything up to and including retrieval runs locally on CPU. The only
network call in the whole pipeline is the Gemini generation step.

## Design rationale

**Chunking — `chunk_size=800`, `chunk_overlap=120`.**
Research papers are dense; 800 characters (roughly 150–200 tokens) is large
enough to keep a full idea or paragraph intact so retrieval doesn't split a
claim from its supporting detail, but small enough that a single chunk stays
on-topic and doesn't dilute a match with unrelated content from elsewhere in
the paper. The 120-character overlap (~15%) protects against a sentence
landing right on a chunk boundary — with no overlap, both halves of that
sentence would end up context-poor and harder to retrieve correctly.

**Embedding model — `all-MiniLM-L6-v2`.**
Chosen for the CPU-only constraint (GTX 1650, 4GB VRAM — not worth invoking
for a 384-dim sentence embedding model). It's ~80MB, runs fast on CPU, and is
a well-established baseline for semantic search over short-to-medium text —
more than sufficient accuracy for a handful of personal documents where the
bottleneck is generation quality (Gemini), not embedding quality.

**Retrieval chain — LangChain Expression Language (LCEL), not `RetrievalQA`.**
`RetrievalQA` was removed from LangChain in the 1.0 rewrite. `rag_chain.py`
composes the same retrieve → format → prompt → generate pipeline directly
from `Runnable`s, which is the current supported way to orchestrate a
retrieval chain and also makes the "return both the answer and the source
chunks" requirement explicit rather than relying on a chain internal.

**Vector store — FAISS over a hosted vector DB.**
For a personal, single-user, low-write-frequency corpus, a hosted vector DB
(Pinecone, Weaviate Cloud, etc.) adds network latency, an account, and
recurring cost for no real benefit — the entire index for a handful of
documents fits comfortably in memory and on disk. FAISS is local-first, free,
and the index is just a folder that can be rebuilt in seconds, which matters
more here than the horizontal scalability a hosted DB offers.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

copy .env.example .env          # then paste your Gemini API key into .env
```

Get a Gemini API key at https://aistudio.google.com/apikey.

## Adding documents / rebuilding the index

1. Drop PDF or DOCX files into `data/`.
2. Rebuild the index:
   ```bash
   python src/ingest.py
   ```
   This reads everything in `data/`, re-chunks it, re-embeds it, and
   overwrites `faiss_index/`. Re-run it whenever `data/` changes.

## Running the assistant

```bash
streamlit run src/app.py
```

Ask a question in the chat box. Each answer is followed by an expandable
**Sources** panel showing which document(s) and chunk(s) it was grounded in.
Use the sidebar to restrict retrieval to a single document.

A **Dashboard** page is available from the sidebar page nav (`src/pages/1_Dashboard.py`):
corpus composition (documents, chunk counts per document), and a live run of the
retrieval evaluation below with a hit-rate@k metric and per-question results table.

You can also query from the command line:

```bash
python src/rag_chain.py
```

## Evaluation

`tests/evaluate_retrieval.py` runs a hand-labelled set of 10 questions
(2–3 per source document) against the retriever only — no LLM call — and
reports **hit-rate@4**: whether the known-correct source document appears
among the top-4 retrieved chunks for each question.

```bash
python tests/evaluate_retrieval.py
```

Edit `TEST_CASES` in that file so `expected_source` matches your actual
filenames in `data/` before running.

Actual output on this corpus (3 documents, 249 chunks, 10 questions):

| Metric | Value |
|---|---|
| Questions evaluated | 10 |
| Hit-rate@4 | 10/10 (100%) |

| Question | Expected source | Result |
|---|---|---|
| What two behavioral signal types are fused to predict employee retention intent? | BA_paper.docx | HIT |
| What percentage of employees globally report being engaged at work? | BA_paper.docx | HIT |
| What is the estimated annual global productivity loss from employee disengagement? | BA_paper.docx | HIT |
| What reactive, self-reported methods do existing HR approaches rely on? | BA_paper.docx | HIT |
| What anomaly detection models are used to detect pump-and-dump manipulation on the NSE? | RFA_PROJECT 3.docx | HIT |
| What data source provides the OHLCV stock data for the fraud surveillance study? | RFA_PROJECT 3.docx | HIT |
| How many NSE-listed companies were analyzed for pump-and-dump detection? | RFA_PROJECT 3.docx | HIT |
| What hit rate did the Price Anomaly Score achieve against SEBI-confirmed events? | RFA_PROJECT 3.docx | HIT |
| What messaging pipeline is used to stream data for hashtag trend detection? | RTA_FINAL_REPORT_1143_1190 (1).docx | HIT |
| What social media platform's data is ingested for real-time hashtag trend detection? | RTA_FINAL_REPORT_1143_1190 (1).docx | HIT |

## Project structure

```
research_rag_assistant/
├── data/                    # source PDFs/DOCX (not committed)
├── src/
│   ├── ingest.py            # load → chunk → embed → build FAISS index + manifest
│   ├── rag_chain.py         # retriever + Gemini LCEL retrieval chain
│   ├── app.py                # Streamlit chat UI with citations
│   └── pages/
│       └── 1_Dashboard.py    # corpus stats + live retrieval evaluation
├── tests/
│   └── evaluate_retrieval.py # hit-rate@k retrieval evaluation
├── requirements.txt
├── .env.example
└── README.md
```
