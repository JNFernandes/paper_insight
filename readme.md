# Paper Insight

> Multi-agent RAG system that analyses any research paper and generates a structured report: summary, state of the art, methodology, results, and a replication guide with starter code.

![Demo](demo.gif)

---

## Overview

Paper Insight accepts a PDF upload or any academic URL (arxiv, ACL Anthology, NeurIPS, etc.) and runs it through a multi-agent pipeline. Each specialist agent retrieves only the relevant sections from the paper using vector search, reasons over them, and contributes a section to the final report.

The system is **field-agnostic** — it works equally well on machine learning papers, civil engineering papers, computational physics, biology, or any other discipline. The replication agent adapts its output to the methodology described: PyTorch for ML papers, NumPy/SciPy for numerical methods, FEM tools for structural engineering.

---

## Demo

<!-- Replace with your actual demo GIF -->
![Paper Insight Demo](docs/demo.gif)

---

## Architecture

```mermaid
flowchart TD
    A1([📄 PDF upload]) --> B
    A2([🔗 Academic URL]) --> MCP

    subgraph MCP ["MCP layer · port 8001"]
        direction TB
        MC[MCP client] -->|SSE| MS[MCP server]
        MS --> F1[arxiv fetcher]
        MS --> F2[ACL fetcher]
        MS --> F3[generic fetcher]
    end

    MCP --> B

    subgraph PIPE ["FastAPI pipeline · port 8000"]
        direction TB
        B[IngestionPyMuPDF · chunk · embed] --> C[(Vector storeChromaDB · Voyage AI)]
        C --> D{ClassifierHaiku}

        D --> E1[Summary agent]
        D --> E2[SOTA agent]
        D --> E3[Methodology agent]
        D --> E4[Results agent]
        D -->|research only| E5[Replication agentstarter code]

        E1 & E2 & E3 & E4 & E5 --> G[Synthesis · Sonnet]
    end

    G --> H([📝 Structured report · .md])

    style A1 fill:#534AB7,color:#fff,stroke:none
    style A2 fill:#1D9E75,color:#fff,stroke:none
    style H  fill:#26215c,color:#fff,stroke:none
    style MC fill:#1D9E75,color:#fff,stroke:none
    style MS fill:#0F6E56,color:#fff,stroke:none
    style F1 fill:#085041,color:#fff,stroke:none
    style F2 fill:#085041,color:#fff,stroke:none
    style F3 fill:#085041,color:#fff,stroke:none
    style B  fill:#1a1d27,color:#e2e8f0,stroke:#2a2d3a
    style C  fill:#1a1d27,color:#e2e8f0,stroke:#2a2d3a
    style D  fill:#BA7517,color:#fff,stroke:none
    style E1 fill:#534AB7,color:#fff,stroke:none
    style E2 fill:#534AB7,color:#fff,stroke:none
    style E3 fill:#534AB7,color:#fff,stroke:none
    style E4 fill:#534AB7,color:#fff,stroke:none
    style E5 fill:#BA7517,color:#fff,stroke:none
    style G  fill:#D85A30,color:#fff,stroke:none
```

---

## Agent pipeline

### 1 — Ingestion

Extracts text from the PDF using PyMuPDF, detects section boundaries (abstract, introduction, methodology, results, etc.), and splits the text into overlapping chunks of ~400 tokens. Each chunk is embedded using **Voyage AI `voyage-3`** — a model specifically optimised for scientific and technical text — and stored in a local **ChromaDB** collection.

### 2 — Classifier agent

Reads the first 3,000 characters of the paper (abstract + introduction) and classifies it as either a **research paper** or a **survey paper**. This drives the rest of the pipeline: the replication agent only runs for research papers.

### 3 — Specialist agents (parallel)

Four agents run in parallel. Each one queries the vector store with targeted natural language questions and receives only the most relevant chunks — not the entire paper.

| Agent | Queries | Output |
|---|---|---|
| **Summary** | main contribution, problem, findings | TL;DR, paragraph summary, key contributions |
| **SOTA** | prior work, baselines, research gap | field overview, related works, paper's position |
| **Methodology** | architecture, hyperparameters, datasets, training | approach, specs, datasets, training setup |
| **Results** | metrics, benchmarks, limitations, ablations | findings, metric values, limitations |

### 4 — Replication agent

Only runs for research papers. Two modes selected automatically:

**Mode 1 — Official repository**: searches the paper text for GitHub URLs, fetches the README, and generates a replication guide from the actual code and commands.

**Mode 2 — Paper description**: if no repository is found, generates starter code based on what the paper describes. Adapts to the field — PyTorch for ML, NumPy/SciPy for numerical methods, FEM tools for structural engineering. Values not specified in the paper are marked `# inferred`.

### 5 — Synthesis

Assembles all agent outputs into a structured markdown report and saves it to disk. The frontend fetches the complete report from the `/report/{paper_id}` endpoint.

---

## MCP integration

Paper Insight includes a custom **Model Context Protocol (MCP) server** that enables fetching papers from any academic publisher — not just arxiv.

### Architecture

```
┌─────────────────────────────────────────────────────┐
│                   FastAPI (port 8000)               │
│                                                     │
│   POST /analyse/url                                 │
│         │                                           │
│         ▼                                           │
│   ┌─────────────────┐      SSE transport            │
│   │  MCP Client     │◄────────────────────────────┐ │
│   │  paper_mcp/     │                             │ │
│   │  client.py      │─────────────────────────────┤ │
│   └─────────────────┘                             │ │
└───────────────────────────────────────────────────┼─┘
                                                    │
                                          ┌─────────▼────────┐
                                          │  MCP Server      │
                                          │  port 8001       │
                                          │                  │
                                          │  Tools:          │
                                          │  • fetch_paper   │
                                          │  • download_pdf  │
                                          │  • search_arxiv  │
                                          └─────────┬────────┘
                                                    │
                              ┌─────────────────────┼──────────────┐
                              ▼                     ▼              ▼
                       ┌────────────┐      ┌──────────────┐  ┌──────────┐
                       │  arxiv     │      │ ACL Anthology│  │ Generic  │
                       │  fetcher   │      │  fetcher     │  │ fetcher  │
                       │ (XML API)  │      │ (JSON API)   │  │ (HTML)   │
                       └────────────┘      └──────────────┘  └──────────┘
```

### Sequence diagram

![MCP sequence diagram](mcp_sequence_white_bg.png)

### MCP tools

The MCP server exposes three tools via SSE transport:

**`fetch_paper(url)`** — extracts metadata and PDF URL from any academic page. Routes to the appropriate fetcher based on the URL domain:
- `arxiv.org` → arxiv XML API (structured, reliable)
- `aclanthology.org` → ACL JSON API
- Any other URL → BeautifulSoup HTML parser using `citation_*` meta tags (Google Scholar standard)

**`download_pdf(url, filename)`** — downloads a PDF to local disk and returns the path.

**`search_arxiv(query, max_results, category)`** — searches arxiv by keyword, title, or author. Supports category filters (e.g. `cs.CL`, `cs.LG`).

### Why a custom MCP server?

Existing MCP servers (GitHub, Notion, etc.) are built for general-purpose tools. No MCP server exists for fetching academic papers from arbitrary publishers. Building a custom one means:
- Any academic URL works, not just arxiv
- The fetcher registry is extensible — add a new publisher by implementing `BaseFetcher`
- The MCP protocol makes the tool callable from any MCP-compatible client

---

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | React + Vite + Tailwind CSS |
| API | FastAPI + SSE streaming |
| Agents | Claude `claude-sonnet-4-6` via Anthropic API |
| Classifier | Claude `claude-haiku-4-5-20251001` (fast + cheap) |
| Orchestration | LangGraph StateGraph |
| Embeddings | Voyage AI `voyage-3` (scientific text) |
| Vector store | ChromaDB (local, persistent) |
| PDF extraction | PyMuPDF |
| MCP transport | SSE (Server-Sent Events) |

---

## Project structure

```
paper_insight/
├── backend/
│   ├── agents/
│   │   ├── classifier.py          paper type detection
│   │   ├── summary_agent.py       TL;DR + contributions
│   │   ├── sota_agent.py          state of the art map
│   │   ├── methodology_agent.py   architecture + datasets + training
│   │   ├── results_agent.py       metrics + limitations + ablations
│   │   ├── replication_agent.py   replication guide with starter code
│   │   ├── fix_code.py            post-processor for code formatting
│   │   └── helpers.py             shared parsing utilities
│   ├── graph/
│   │   ├── pipeline.py            LangGraph StateGraph
│   │   └── state.py               PaperState TypedDict (33 fields)
│   ├── paper_mcp/
│   │   ├── server.py              FastMCP server (port 8001)
│   │   ├── client.py              MCP client used by api.py
│   │   └── fetchers/
│   │       ├── base.py            BaseFetcher ABC + PaperMeta
│   │       ├── arxiv.py           arxiv XML API
│   │       ├── acl.py             ACL Anthology JSON API
│   │       └── generic.py         BeautifulSoup HTML parser
│   ├── tools/
│   │   ├── ingestion.py           PDF extraction + chunking
│   │   ├── vector_store.py        ChromaDB + Voyage embeddings
│   │   └── store_singleton.py     shared store instance
│   ├── tracing/
│   │   └── logger.py              pipeline tracing
│   ├── api.py                     FastAPI + SSE endpoints
│   ├── main.py                    CLI entry point
│   └── requirements.txt
└── frontend/
    └── src/
        ├── App.jsx                chat UI + report rendering
        ├── index.css              styles
        └── main.jsx
```

---

## Getting started

### Prerequisites

- Python 3.11+
- Node.js 18+
- [Anthropic API key](https://console.anthropic.com)
- [Voyage AI API key](https://dash.voyageai.com) — free tier gives 200M tokens

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create `backend/.env`:

```env
ANTHROPIC_API_KEY=sk-ant-...
VOYAGE_API_KEY=vk-...
```

### Run

Three terminals:

```bash
# Terminal 1 — MCP server (optional, enables URL fetching)
cd backend
python paper_mcp/server.py

# Terminal 2 — FastAPI
cd backend
uvicorn api:app --reload --port 8000

# Terminal 3 — Frontend
cd frontend
npm install
npm run dev
```

Open [http://localhost:5175](http://localhost:5175)

### CLI (no frontend needed)

```bash
cd backend

# analyse a local PDF
python main.py --pdf data/1706.03762.pdf --output report.md

# analyse from arxiv URL (direct HTTP, no MCP needed)
python main.py --url https://arxiv.org/abs/1706.03762 --output report.md

# re-use cached vector index
python main.py --pdf data/1706.03762.pdf --use-cache --output report.md
```

---

## Example output

Paper Insight was tested on papers from multiple fields:

| Paper | Field | Replication mode |
|---|---|---|
| Attention Is All You Need (Vaswani et al.) | NLP / ML | Paper description → PyTorch Transformer |
| BERT (Devlin et al.) | NLP / ML | Paper description → PyTorch + HuggingFace |
| Numerical models for seismic assessment of masonry tower (Peña et al.) | Civil Engineering | Paper description → Python + NumPy/SciPy FEM |

The replication agent correctly identified the civil engineering paper as a FEM simulation problem and generated NumPy-based code rather than PyTorch — demonstrating field-agnostic behaviour.

---

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Anthropic API key for agent LLM calls |
| `VOYAGE_API_KEY` | Yes | Voyage AI key for embeddings |
| `MCP_SERVER_URL` | No | MCP server URL (default: `http://localhost:8001/sse`) |
| `LANGCHAIN_TRACING_V2` | No | Set to `false` to disable LangSmith tracing |

---

## Part of a portfolio series

Paper Insight is one of four agent systems built as a portfolio:

| Project | Description |
|---|---|
| **CodeSentinel** | Multi-agent code review system |
| **Aria Analytics** | Natural language to SQL analytics agent |
| **Verdict** | General-purpose agent evaluation framework |
| **Paper Insight** | Multi-agent research paper analysis with RAG + MCP |

---

## License

MIT