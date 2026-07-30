"""
Paper Insight pipeline — LangGraph StateGraph.

Flow:
    ingest → classify → specialists (parallel) → synthesise → END

Specialist fan-out:
    Phase 1 (always):   summary, sota, methodology, results
    Phase 2 (research): replication (skipped for surveys)
"""

import asyncio
import time
from langgraph.graph import StateGraph, END

from graph.state import PaperState
from agents.classifier import classifier_agent
from agents.summary_agent import summary_agent
from agents.sota_agent import sota_agent
from agents.methodology_agent import methodology_agent
from agents.results_agent import results_agent
from agents.replication_agent import replication_agent
from tools.store_singleton import get_store
from tracing.logger import make_trace


# ── Ingestion node ────────────────────────────────────────────────────────────

async def ingest_node(state: PaperState) -> PaperState:
    """
    Extracts PDF text, chunks it, and indexes into Chroma.
    Skipped if chunks are already indexed.
    """
    start = time.time()
    store = get_store()

    # check if already indexed
    if store.paper_exists(state["paper_id"]):
        count = store.chunk_count(state["paper_id"])
        print(f"  Ingest: using cached index ({count} chunks)")

        # still need paper_text for the classifier
        if state.get("pdf_path") and not state.get("paper_text"):
            from tools.ingestion import extract_pdf
            paper = extract_pdf(state["pdf_path"])
            paper_text   = paper.full_text
            paper_title  = paper.title
            image_count  = paper.metadata.get("image_count", 0)
            table_count  = paper.metadata.get("table_count", 0)
        else:
            paper_text  = state.get("paper_text", "")
            paper_title = state.get("paper_title", "")
            image_count = state.get("image_count", 0)
            table_count = state.get("table_count", 0)

        trace = make_trace("ingest", "ok", start,
                        metadata={"source": "cache", "chunks": count})
        return {
            **state,
            "paper_text":     paper_text,
            "paper_title":    paper_title,
            "chunks_indexed": True,
            "chunk_count":    count,
            "image_count":    image_count,
            "table_count":    table_count,
            "traces":         state["traces"] + [trace],
        }

    try:
        if state.get("pdf_path"):
            from tools.ingestion import extract_pdf, chunk_paper
            paper = extract_pdf(state["pdf_path"])
        elif state.get("source_url"):
            from tools.ingestion import extract_from_url, chunk_paper
            paper = extract_from_url(state["source_url"])
        else:
            raise ValueError("No pdf_path or source_url provided")

        paper_text = paper.full_text
        chunks     = await chunk_paper(paper)
        count      = store.index_paper(chunks)

        trace = make_trace(
            "ingest", "ok", start,
            metadata={"chunks": count, "pages": paper.metadata["page_count"]}
        )
        print(f"  Ingest: {count} chunks indexed ({paper.metadata['page_count']} pages)")

        return {
            **state,
            "paper_title":    paper.title,
            "paper_text":     paper_text,
            "chunks_indexed": True,
            "chunk_count":    count,
            "image_count":    paper.metadata.get("image_count", 0),
            "table_count":    paper.metadata.get("table_count", 0),
            "traces":         state["traces"] + [trace],
        }

    except Exception as e:
        trace = make_trace("ingest", "error", start, error=str(e))
        print(f"  Ingest failed: {e}")
        return {
            **state,
            "chunks_indexed": False,
            "chunk_count":    0,
            "image_count":    0,
            "table_count":    0,
            "traces":         state["traces"] + [trace],
        }


# ── Parallel specialist fan-out ───────────────────────────────────────────────

async def run_specialists(state: PaperState) -> PaperState:
    """
    Runs specialist agents in parallel.
    Phase 1 (always): summary, sota, methodology, results
    Phase 2 (research only): replication
    """
    paper_type = state.get("paper_type", "research")

    print(f"  Running 4 specialist agents in parallel...")
    results = await asyncio.gather(
        summary_agent(state),
        sota_agent(state),
        methodology_agent(state),
        results_agent(state),
        return_exceptions=True,
    )

    # merge phase 1 results
    merged         = dict(state)
    base_len       = len(state["traces"])
    all_traces     = list(state["traces"])

    for result in results:
        if isinstance(result, Exception):
            print(f"  Specialist failed: {result}")
        else:
            for key, value in result.items():
                if key == "traces":
                    all_traces.extend(value[base_len:])
                elif value is not None and key != "traces":
                    merged[key] = value

    merged["traces"] = all_traces

    # phase 2 — replication for research papers only
    if paper_type == "research":
        print(f"  Running replication agent...")
        try:
            rep_result = await replication_agent(merged)
            for key, value in rep_result.items():
                if key == "traces":
                    merged["traces"].extend(value[len(merged["traces"]):])
                elif value is not None and key != "traces":
                    merged[key] = value
        except Exception as e:
            print(f"  Replication agent failed: {e}")
    else:
        print(f"  Skipping replication agent (survey paper)")

    return merged


# ── Synthesis node ────────────────────────────────────────────────────────────

async def synthesis_node(state: PaperState) -> PaperState:
    """Combines all specialist results into a structured report."""
    start      = time.time()
    paper_type = state.get("paper_type", "research")
    title      = state.get("paper_title", "Unknown Paper")
    sections   = []

    # header
    header = f"# {title}\n\n"
    header += f"**Type:** {paper_type.capitalize()} paper"
    if state.get("paper_type_confidence"):
        header += f" ({state['paper_type_confidence']:.0%} confidence)"
    header += "\n"
    if state.get("source_url"):
        header += f"**Source:** {state['source_url']}\n"
    if state.get("image_count") or state.get("table_count"):
        header += f"**Extracted:** {state.get('image_count', 0)} figures, {state.get('table_count', 0)} tables\n"
    sections.append(header)

    if state.get("tldr"):
        sections.append(f"## TL;DR\n{state['tldr']}")

    if state.get("summary"):
        sections.append(f"## Summary\n{state['summary']}")

    if state.get("key_contributions"):
        contrib_text = "\n".join(f"- {c}" for c in state["key_contributions"])
        sections.append(f"## Key contributions\n{contrib_text}")

    if state.get("sota_summary"):
        sota = f"## State of the art\n{state['sota_summary']}"
        if state.get("field_position"):
            sota += f"\n\n**Position:** {state['field_position']}"
        sections.append(sota)

    if state.get("methodology"):
        method = f"## Methodology\n{state['methodology']}"
        if state.get("architecture"):
            method += f"\n\n### Architecture\n{state['architecture']}"
        if state.get("datasets"):
            ds = "\n".join(f"- {d}" for d in state["datasets"])
            method += f"\n\n### Datasets\n{ds}"
        if state.get("training_setup"):
            method += f"\n\n### Training setup\n{state['training_setup']}"
        if state.get("evaluation_setup"):
            method += f"\n\n### Evaluation setup\n{state['evaluation_setup']}"
        sections.append(method)

    if state.get("results"):
        res = f"## Results\n{state['results']}"
        if state.get("metrics"):
            metrics_text = "\n".join(f"- {m['metric']}" for m in state["metrics"])
            res += f"\n\n### Metrics\n{metrics_text}"
        if state.get("limitations"):
            lim_text = "\n".join(f"- {l}" for l in state["limitations"])
            res += f"\n\n### Limitations\n{lim_text}"
        if state.get("ablations"):
            res += f"\n\n### Ablations\n{state['ablations']}"
        sections.append(res)

    if paper_type == "research" and state.get("replication_guide"):
        rep = state["replication_guide"]
        if state.get("github_url"):
            rep = f"**GitHub:** {state['github_url']}\n\n" + rep
        sections.append(rep)

    final_report    = "\n\n---\n\n".join(sections)
    report_sections = ["header", "tldr", "summary", "contributions",
                       "sota", "methodology", "results"]
    if paper_type == "research":
        report_sections.append("replication")

    trace = make_trace("synthesis", "ok", start,
                       metadata={"sections": len(sections)})
    print(f"  Synthesis: {len(sections)} sections, {len(final_report)} chars")

    return {
        **state,
        "final_report":    final_report,
        "report_sections": report_sections,
        "traces":          state["traces"] + [trace],
    }


# ── Routing ───────────────────────────────────────────────────────────────────

def route_after_ingest(state: PaperState) -> str:
    if not state.get("chunks_indexed"):
        return "end"
    return "classify"


# ── Build graph ───────────────────────────────────────────────────────────────

def build_graph():
    graph = StateGraph(PaperState)

    graph.add_node("ingest",      ingest_node)
    graph.add_node("classify",    classifier_agent)
    graph.add_node("specialists", run_specialists)
    graph.add_node("synthesise",  synthesis_node)

    graph.set_entry_point("ingest")

    graph.add_conditional_edges(
        "ingest",
        route_after_ingest,
        {"classify": "classify", "end": END}
    )

    graph.add_edge("classify",    "specialists")
    graph.add_edge("specialists", "synthesise")
    graph.add_edge("synthesise",  END)

    return graph.compile()


pipeline = build_graph()