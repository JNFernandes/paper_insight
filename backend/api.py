"""
Paper Insight API — FastAPI server with SSE streaming.

Endpoints:
    POST /analyse/pdf      upload a PDF file → SSE stream of progress + report
    POST /analyse/url      provide arxiv URL → SSE stream of progress + report
    GET  /papers           list previously analysed papers
    GET  /report/{id}      get cached report for a paper
    GET  /health           health check

SSE event types:
    start                  pipeline started
    ingest                 PDF extracted and indexed
    classifier             paper type detected
    agent_done             one specialist agent completed
    synthesis              report generated
    complete               full report ready — includes final_report field
    error                  something failed
"""

import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import AsyncGenerator

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from tools.ingestion import extract_pdf, extract_from_url, chunk_paper, _make_paper_id
from tools.vector_store import VectorStore
from tools.store_singleton import set_store, get_store
from agents.classifier import classifier_agent
from agents.summary_agent import summary_agent
from agents.sota_agent import sota_agent
from agents.methodology_agent import methodology_agent
from agents.results_agent import results_agent
from agents.replication_agent import replication_agent
from graph.pipeline import synthesis_node
from tracing.logger import make_trace

app = FastAPI(title="Paper Insight", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_DIR    = Path("data")
UPLOAD_DIR  = DATA_DIR / "uploads"
REPORT_DIR  = DATA_DIR / "reports"

for d in [DATA_DIR, UPLOAD_DIR, REPORT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# initialise singleton store at startup
set_store(VectorStore())


# ── SSE helpers ───────────────────────────────────────────────────────────────

def sse(event: str, **kwargs) -> str:
    """Format a Server-Sent Event."""
    payload = {"event": event, **kwargs}
    return f"data: {json.dumps(payload)}\n\n"


# ── Core streaming pipeline ───────────────────────────────────────────────────

async def stream_analysis(
    pdf_path:   str | None = None,
    source_url: str | None = None,
    paper_id:   str | None = None,
) -> AsyncGenerator[str, None]:
    """
    Run the full Paper Insight pipeline and yield SSE events.
    Each agent completion yields an event so the frontend updates live.
    """

    # use singleton store — don't create new instance each request
    store = get_store()

    try:
        # ── Step 1: Ingest ────────────────────────────────────────────────────
        yield sse("ingest_start", message="Extracting and indexing paper...")

        if store.paper_exists(paper_id):
            # use cached index but still extract text for classifier
            count = store.chunk_count(paper_id)
            if pdf_path:
                paper       = extract_pdf(pdf_path)
                paper_text  = paper.full_text
                title       = paper.title
                image_count = paper.metadata.get("image_count", 0)
                table_count = paper.metadata.get("table_count", 0)
            else:
                paper_text  = ""
                title       = "Paper"
                image_count = 0
                table_count = 0
            yield sse("ingest", chunks=count, cached=True,
                      message=f"Using cached index ({count} chunks)")
        else:
            if pdf_path:
                paper = extract_pdf(pdf_path)
            else:
                yield sse("ingest_start", message="Downloading paper from arxiv...")
                paper = extract_from_url(source_url, save_dir=str(DATA_DIR))

            paper_text  = paper.full_text
            title       = paper.title
            image_count = paper.metadata.get("image_count", 0)
            table_count = paper.metadata.get("table_count", 0)
            chunks      = await chunk_paper(paper)
            count       = store.index_paper(chunks)
            yield sse("ingest", chunks=count, cached=False,
                      message=f"Indexed {count} chunks ({paper.metadata['page_count']} pages)",
                      images=image_count, tables=table_count)

        # ── Step 2: Classify ──────────────────────────────────────────────────
        yield sse("classify_start", message="Detecting paper type...")

        state = {
            "paper_id":              paper_id,
            "paper_title":           title,
            "paper_text":            paper_text,
            "pdf_path":              pdf_path,
            "source_url":            source_url,
            "chunks_indexed":        True,
            "chunk_count":           count,
            "image_count":           image_count,
            "table_count":           table_count,
            "paper_type":            None,
            "paper_type_confidence": None,
            "paper_type_reasoning":  None,
            "tldr":                  None,
            "summary":               None,
            "key_contributions":     None,
            "sota_summary":          None,
            "related_works":         None,
            "field_position":        None,
            "methodology":           None,
            "architecture":          None,
            "datasets":              None,
            "training_setup":        None,
            "evaluation_setup":      None,
            "results":               None,
            "metrics":               None,
            "benchmarks":            None,
            "limitations":           None,
            "ablations":             None,
            "replication_guide":     None,
            "replication_source":    None,
            "github_url":            None,
            "dependencies":          None,
            "final_report":          None,
            "report_sections":       None,
            "traces":                [],
        }

        state = await classifier_agent(state)
        paper_type = state.get("paper_type", "research")

        yield sse("classifier",
                  paper_type  = paper_type,
                  confidence  = state.get("paper_type_confidence"),
                  reasoning   = state.get("paper_type_reasoning"),
                  message     = f"Detected: {paper_type} paper ({state.get('paper_type_confidence', 0):.0%} confidence)")

        # ── Step 3: Specialists in parallel ───────────────────────────────────
        yield sse("agents_start",
                  agents   = ["summary", "sota", "methodology", "results"],
                  message  = "Running specialist agents in parallel...")

        # run phase 1 in parallel — collect results as they complete
        tasks = {
            "summary":     asyncio.create_task(summary_agent(state)),
            "sota":        asyncio.create_task(sota_agent(state)),
            "methodology": asyncio.create_task(methodology_agent(state)),
            "results":     asyncio.create_task(results_agent(state)),
        }

        merged     = dict(state)
        base_len   = len(state["traces"])
        all_traces = list(state["traces"])

        # yield events as each task completes
        pending = dict(tasks)
        while pending:
            done, _ = await asyncio.wait(
                pending.values(),
                return_when=asyncio.FIRST_COMPLETED
            )
            for fut in done:
                # find which agent finished
                agent_name = next(k for k, v in pending.items() if v is fut)
                pending.pop(agent_name)

                try:
                    result = fut.result()
                    for key, value in result.items():
                        if key == "traces":
                            all_traces.extend(value[base_len:])
                        elif value is not None and key != "traces":
                            merged[key] = value
                    yield sse("agent_done",
                              agent   = agent_name,
                              message = f"{agent_name} agent completed")
                except Exception as e:
                    yield sse("agent_error",
                              agent   = agent_name,
                              error   = str(e),
                              message = f"{agent_name} agent failed: {e}")

        merged["traces"] = all_traces

        # ── Step 4: Replication (research only) ───────────────────────────────
        if paper_type == "research":
            yield sse("replication_start", message="Generating replication guide...")
            try:
                rep_result = await replication_agent(merged)
                for key, value in rep_result.items():
                    if key == "traces":
                        merged["traces"].extend(value[len(merged["traces"]):])
                    elif value is not None and key != "traces":
                        merged[key] = value
                yield sse("agent_done", agent="replication",
                          source  = merged.get("replication_source"),
                          github  = merged.get("github_url"),
                          message = "Replication guide generated")
            except Exception as e:
                yield sse("agent_error", agent="replication", error=str(e),
                          message=f"Replication agent failed: {e}")
        else:
            yield sse("agent_done", agent="replication",
                      message="Replication skipped (survey paper)")

        # ── Step 5: Synthesis ─────────────────────────────────────────────────
        yield sse("synthesis_start", message="Writing final report...")
        merged = await synthesis_node(merged)
        report = merged.get("final_report", "")

        # save report to disk
        report_path = REPORT_DIR / f"{paper_id}.md"
        report_path.write_text(report, encoding="utf-8")

        yield sse("synthesis",
                  sections = len(merged.get("report_sections", [])),
                  message  = "Report complete")

        # ── Step 6: Complete ──────────────────────────────────────────────────
        yield sse("complete",
                  paper_id   = paper_id,
                  paper_type = paper_type,
                  title      = title,
                  github_url = merged.get("github_url"),
                  message    = "Analysis complete")

    except Exception as e:
        yield sse("error", error=str(e), message=f"Pipeline failed: {e}")


# ── Endpoints ─────────────────────────────────────────────────────────────────

class UrlRequest(BaseModel):
    url: str


@app.post("/analyse/pdf")
async def analyse_pdf(file: UploadFile = File(...)):
    """Upload a PDF and stream analysis progress."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")

    # save with original filename so paper_id is consistent
    original_stem = Path(file.filename).stem
    paper_id      = _make_paper_id(original_stem)
    # save as original filename — paper_id derived from same stem every time
    save_path = UPLOAD_DIR / file.filename
    save_path.write_bytes(await file.read())

    return StreamingResponse(
        stream_analysis(pdf_path=str(save_path), paper_id=paper_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/analyse/url")
async def analyse_url(req: UrlRequest):
    """
    Provide any academic URL and stream analysis progress.
    Uses the MCP server to fetch metadata and PDF for any publisher.
    Falls back to direct HTTP download if MCP server is unavailable.
    """
    url = req.url.strip()
    if not url:
        raise HTTPException(400, "URL is required")

    return StreamingResponse(
        stream_analysis_url(url),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def stream_analysis_url(url: str):
    """Stream analysis for a URL — uses MCP client to fetch + download."""
    yield sse("fetch_start", message=f"Fetching paper from {url}...")

    pdf_path = None
    paper_id = _make_paper_id(url.split("/")[-1].replace(".pdf", ""))

    # try MCP client first
    try:
        from paper_mcp.client import fetch_and_download
        meta, pdf_path = await fetch_and_download(url)
        # keep paper_id from URL — pdf_path is used exactly as downloaded
        paper_id = _make_paper_id(url.split("/")[-1].replace(".pdf", ""))
        yield sse("fetch_done",
                  title   = meta.get("title", ""),
                  source  = meta.get("source", ""),
                  message = f"Found: {meta.get('title', 'paper')} via MCP")

    except Exception as mcp_err:
        # fallback to direct HTTP download
        yield sse("fetch_fallback",
                  message = f"MCP unavailable ({mcp_err}) — using direct download")
        try:
            from tools.ingestion import extract_from_url, _normalise_arxiv_url, _url_to_filename
            import requests as _req
            # download the PDF directly
            pdf_url   = _normalise_arxiv_url(url)
            filename  = _url_to_filename(pdf_url)
            save_path = DATA_DIR / filename
            r = _req.get(pdf_url, timeout=60, headers={"User-Agent": "PaperInsight/1.0"})
            r.raise_for_status()
            save_path.write_bytes(r.content)
            pdf_path = str(save_path)
            paper_id = _make_paper_id(save_path.stem)
            yield sse("fetch_done",
                      title   = filename,
                      source  = "direct",
                      message = f"Downloaded via direct HTTP ({len(r.content)//1024}KB)")
        except Exception as http_err:
            yield sse("error", error=str(http_err),
                      message=f"Could not fetch paper: {http_err}")
            return

    # hand off to main pipeline
    async for event in stream_analysis(pdf_path=pdf_path, paper_id=paper_id):
        yield event


@app.get("/papers")
async def list_papers():
    """List all previously analysed papers."""
    store  = get_store()
    papers = []
    for report_file in sorted(REPORT_DIR.glob("*.md"), key=lambda f: f.stat().st_mtime, reverse=True):
        paper_id = report_file.stem
        papers.append({
            "paper_id":     paper_id,
            "has_report":   True,
            "analysed_at":  report_file.stat().st_mtime,
        })
    return {"papers": papers}


@app.get("/report/{paper_id}")
async def get_report(paper_id: str):
    """Get cached report for a paper."""
    report_path = REPORT_DIR / f"{paper_id}.md"
    if not report_path.exists():
        raise HTTPException(404, f"No report found for paper: {paper_id}")
    return {"paper_id": paper_id, "report": report_path.read_text(encoding="utf-8")}


@app.get("/health")
async def health():
    return {"status": "ok", "service": "Paper Insight"}