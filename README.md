# Slooze AI Agent — Take-Home Challenge

Solutions for **Challenge A** (Web Search Agent) and **Challenge B**
(PDF Summarization & Q&A) built with Python, LangChain, OpenAI, Tavily,
FAISS, and pdfplumber.

---

## Setup

### 1. Clone & install dependencies

```bash
git clone https://github.com/your-username/slooze-ai-challenge.git
cd slooze-ai-challenge
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and fill in your API keys
```

| Variable         | Description                              | Required |
|------------------|------------------------------------------|----------|
| `OPENAI_API_KEY` | OpenAI API key                           | ✅        |
| `TAVILY_API_KEY` | Tavily search API key (free at tavily.com) | ✅ (A only) |
| `OPENAI_MODEL`   | Model name (default: `gpt-4o-mini`)      | optional  |

---

## Running the Project

### Challenge A — Web Search Agent

```bash
python main.py search "What are the latest MacBook specs in 2026?"
```

**Example output:**

```
Query: What are the latest MacBook specs in 2026?

Answer:
Recent MacBook Pro models feature Apple's M5 family chips...

Sources:
  [1] https://www.apple.com/macbook-pro/
  [2] https://www.macrumors.com/guide/macbook-pro/
```

### Challenge B — PDF Q&A Agent

```bash
python main.py pdf path/to/your/document.pdf
```

The agent will:
1. Extract and embed the document
2. Print a summary automatically
3. Enter an interactive Q&A loop

---

## Architecture Overview

### Challenge A

```
User Query
    │
    ▼
Tavily Web Search  ──►  Top-N Results (title + URL + snippet)
    │
    ▼
OpenAI LLM  ──►  Grounded answer with inline source citations
    │
    ▼
Formatted Output (answer + source list)
```

### Challenge B

```
PDF File
    │
    ▼
pdfplumber (text extraction, page-aware)
    │
    ▼
RecursiveCharacterTextSplitter (1000 chars, 200 overlap)
    │
    ▼
OpenAI Embeddings  ──►  FAISS Vector Store
                              │
         User Question ───────┘
                              │
                    Similarity Search (top-4 chunks)
                              │
                              ▼
                         OpenAI LLM (RAG)
                              │
                              ▼
                      Grounded Answer
```

---

## Design Decisions & Trade-offs

| Decision | Rationale | Trade-off |
|---|---|---|
| **Tavily** for search | Rich metadata, relevance scores, LangChain-native | Paid API (free tier available) |
| **FAISS** for vector store | Zero infra, runs fully locally | Not persistent across restarts (can add `save_local`) |
| **pdfplumber** for extraction | Handles tables & layouts better than PyPDF2 | Slower on very large PDFs |
| **gpt-4o-mini** default | Cost-effective, strong reasoning | Swap to `gpt-4o` for higher accuracy |
| **Chunk size 1000 / overlap 200** | Balances context richness with retrieval precision | Larger chunks = more context but less precise retrieval |
| **Top-K = 4** for retrieval | Covers most multi-part questions without exceeding context | May miss edge cases in very long docs |

---

## Dependencies

- `openai` — LLM completions + embeddings
- `tavily-python` — Web search API
- `langchain` / `langchain-openai` / `langchain-community` — RAG orchestration
- `faiss-cpu` — Local vector similarity search
- `pdfplumber` — PDF text extraction
- `python-dotenv` — Environment variable management
- `rich` — Terminal formatting