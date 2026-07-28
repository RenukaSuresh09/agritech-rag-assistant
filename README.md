🌾 Agritech Analyst Assistant (RAG)

A retrieval-augmented generation (RAG) tool that answers analyst-style questions over SEC 10-K filings from agritech companies with citations back to the exact source filing.

Live demo: [agritech-rag-assistant.streamlit.app](https://agritech-rag-assistant-ugxylsnprdozfbwwweaums.streamlit.app/)


Why this project

Most RAG portfolio projects use mega-cap filings (Apple, Tesla) that are clean, heavily templated, and have been used in dozens of near-identical tutorials. This project deliberately picks a less-covered sector **agritech** — and a set of companies chosen specifically to create contrast:

- Deere & Company — mature, diversified industrial giant with cyclical, macro-driven risk
- Corteva, Inc. — agricultural science/seeds mid-cap
- AppHarvest, Inc. — early-stage indoor vertical farming company (filed for bankruptcy in 2024), with existential, liquidity-driven risk

This contrast produces genuinely interesting comparative questions ("how does risk differ between a legacy equipment maker and a startup?") rather than single-document lookups.

What it does

Ask a question in plain English — e.g. "What are Deere's main risk factors?" or "Compare the financial risk profile of a large equipment manufacturer versus a small vertical farming startup" — and the assistant:

1. Retrieves the most relevant passages from the actual SEC filings
2. Generates an answer grounded only in that retrieved text
3. Cites which filing (company + date) each part of the answer came from
4. Explicitly refuses to answer if the filings don't contain the information — verified through testing (see Evaluation below)

Architecture:

SEC EDGAR (raw 10-K filings)
        ↓
  HTML parsing + XBRL cleanup (BeautifulSoup)
        ↓
  Section-aware chunking (LangChain RecursiveCharacterTextSplitter)
        ↓
  Embeddings (sentence-transformers, all-MiniLM-L6-v2)
        ↓
  Vector store (ChromaDB, persisted locally)
        ↓
  Retrieval (semantic search, top-k chunks + metadata filtering by company)
        ↓
  Generation (Gemini API, grounded prompt with citation instructions)
        ↓
  Streamlit chat interface (deployed on Streamlit Community Cloud)

  

Data: 6 filings (2 each for Deere, Corteva, AppHarvest), ~1.9M characters total, chunked into 2,625 chunks (~1000 characters each, 150-character overlap).

Key design decisions

- Chunk size (1000 chars) and overlap (150 chars): small enough for precise retrieval, large enough to preserve context; overlap prevents key information from being awkwardly split across chunk boundaries.
- Metadata tagging on every chunk (company + filing date): this is what makes citation possible.
- Explicit "don't hallucinate" instruction in the prompt, tested directly (see below) rather than assumed.
- Open-source embeddings (local, free) + Gemini for generation (free tier): keeps the entire pipeline reproducible at zero cost.

Evaluation

Most RAG portfolio projects skip systematic evaluation entirely. This one includes a small but real test set — questions with independently verifiable answers, run automatically against the deployed pipeline.

| Question | Type | Result |
|---|---|---|
| What business segments does Deere operate in? | Factual | 100% keyword match |
| What financial difficulties has AppHarvest faced? | Factual | 75-100% keyword match |
| What does Corteva say about seed and crop protection? | Factual | 100% keyword match |
| What are Deere's currency/interest rate risk exposures? | Factual | 67% keyword match |
| Does Deere's 10-K mention acquiring a space technology company? | Hallucination check | **Correctly refused** |

Average factual accuracy: 85%** (keyword-match methodology). Hallucination resistance: passed.

A methodology note worth highlighting: the initial keyword-based eval flagged a false negative on the hallucination check — the model answered correctly ("no mention found") but phrased it differently than the exact keywords expected. This was fixed by switching to broader negation-detection instead of exact-phrase matching.

Known limitations

- Retrieval trades completeness for precision. A question like "what are all of Deere's risk factors" pulls back the top-k most semantically similar chunks, not the entirety of Item 1A.
- Keyword-based evaluation is a proxy, not a perfect measure.
- Free-tier embedding/generation models were used deliberately to keep the project reproducible at zero cost.

Tech stack

Python · LangChain (text splitting) · ChromaDB · sentence-transformers · Google Gemini API · Streamlit · BeautifulSoup · SEC EDGAR API

Running it locally

```bash
git clone https://github.com/RenukaSuresh09/agritech-rag-assistant.git
cd agritech-rag-assistant
pip install -r requirements.txt
```

Create a `.env` file in the project root:
```
GEMINI_API_KEY=your-key-here
```

Then run the notebooks in `notebooks/` in order to rebuild the vector store, and launch the app:
```bash
streamlit run app.py
```

Project structure

```
agritech-rag-assistant/
├── data/raw/          # Downloaded 10-K filings (Deere, Corteva, AppHarvest)
├── notebooks/          # Full build process: ingestion → chunking → embedding → RAG → eval
├── src/
│   └── rag_pipeline.py # Core retrieval + generation logic (used by app.py)
├── app.py               # Streamlit chat interface
└── requirements.txt
```
