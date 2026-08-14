"""Load the FAISS index and answer questions with Gemini, grounded in
retrieved chunks only.

Usage:
    from rag_chain import answer_question
    result = answer_question("What model architecture does the retention paper use?")
    print(result["answer"])
    print(result["sources"])
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

INDEX_DIR = Path(__file__).resolve().parent.parent / "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEMINI_MODEL = "gemini-2.5-flash"
TOP_K = 4

PROMPT_TEMPLATE = """You are a research assistant answering questions using ONLY the
context below, which was retrieved from the user's own papers and project reports.

Rules:
- Answer strictly from the context. Do not use outside knowledge.
- If the context does not contain enough information to answer, respond exactly:
  "not found in my documents"
- Be concise and factual. Quote or paraphrase the context; do not speculate.

Context:
{context}

Question: {question}

Answer:"""

PROMPT = PromptTemplate(
    template=PROMPT_TEMPLATE, input_variables=["context", "question"]
)


def load_vectorstore() -> FAISS:
    if not INDEX_DIR.exists():
        raise FileNotFoundError(
            f"No index found at {INDEX_DIR}. Run `python src/ingest.py` first."
        )
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
    )
    # Safe here: the index is built locally by ingest.py, never loaded from
    # an untrusted source.
    return FAISS.load_local(
        str(INDEX_DIR), embeddings, allow_dangerous_deserialization=True
    )


def _format_docs(docs: list) -> str:
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain(vectorstore: FAISS, source_filter: str | None = None):
    """Build an LCEL retrieval chain that returns both the answer and the
    retrieved source documents.

    (RetrievalQA was removed in LangChain 1.x in favor of composing
    Runnables directly — this is the current equivalent.)
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GOOGLE_API_KEY not set. Copy .env.example to .env and add your key."
        )

    search_kwargs = {"k": TOP_K}
    if source_filter and source_filter != "All":
        search_kwargs["filter"] = {"source_filename": source_filter}
        # FAISS applies the metadata filter AFTER fetching fetch_k nearest
        # neighbours (default 20). For a query whose nearest neighbours are
        # dominated by other documents, that can filter down to zero hits.
        # Search the whole index so filtering by document is reliable.
        search_kwargs["fetch_k"] = vectorstore.index.ntotal
    retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=api_key,
        temperature=0,
    )

    generate = (
        (lambda x: {"context": _format_docs(x["docs"]), "question": x["question"]})
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return RunnableParallel(
        {"docs": retriever, "question": RunnablePassthrough()}
    ) | RunnablePassthrough.assign(answer=generate)


def answer_question(
    question: str,
    vectorstore: FAISS | None = None,
    source_filter: str | None = None,
) -> dict:
    """Run one question through the RAG chain.

    Returns {"answer": str, "sources": [{"filename", "chunk_id", "snippet"}]}.
    """
    vectorstore = vectorstore or load_vectorstore()
    chain = build_chain(vectorstore, source_filter=source_filter)
    result = chain.invoke(question)

    sources = [
        {
            "filename": doc.metadata.get("source_filename", "unknown"),
            "chunk_id": doc.metadata.get("chunk_id", "unknown"),
            "snippet": doc.page_content[:300].strip(),
        }
        for doc in result["docs"]
    ]

    return {"answer": result["answer"], "sources": sources}


if __name__ == "__main__":
    vs = load_vectorstore()
    while True:
        query = input("\nQuestion (blank to quit): ").strip()
        if not query:
            break
        out = answer_question(query, vectorstore=vs)
        print(f"\n{out['answer']}\n")
        for s in out["sources"]:
            print(f"  - {s['filename']} ({s['chunk_id']})")
