"""
Shared state for the Paper Insight pipeline.

One PaperState dict flows through every node.
Each agent reads from it and writes only to its own field.

Who fills what:
    You (main.py)           → paper_id, paper_title, paper_text,
                              pdf_path, source_url
    ingestion node          → chunks_indexed (bool)
    classifier_agent        → paper_type, paper_type_confidence,
                              paper_type_reasoning
    summary_agent           → summary, key_contributions, tldr
    sota_agent              → sota_summary, related_works, field_position
    methodology_agent       → methodology, architecture, datasets,
                              training_setup, evaluation_setup
    results_agent           → results, metrics, benchmarks,
                              limitations, ablations
    replication_agent       → replication_guide, replication_source,
                              github_url, dependencies
    synthesis_agent         → final_report, report_sections
    tracing                 → traces
"""

from typing import TypedDict, Optional


class PaperState(TypedDict):

    # ── Input ─────────────────────────────────────────────────────────────────
    paper_id:    str              # stable ID from ingestion pipeline
    paper_title: str              # extracted or provided title
    paper_text:  str              # full extracted text (for classifier)
    pdf_path:    Optional[str]    # path to local PDF file
    source_url:  Optional[str]    # arxiv URL if fetched from web

    # ── Ingestion ─────────────────────────────────────────────────────────────
    chunks_indexed: bool          # True once vector store is populated
    chunk_count:    int           # number of chunks in vector store
    image_count:    int           # number of figures extracted
    table_count:    int           # number of tables extracted

    # ── Classification ────────────────────────────────────────────────────────
    paper_type:            Optional[str]   # "research" | "survey"
    paper_type_confidence: Optional[float] # 0.0–1.0
    paper_type_reasoning:  Optional[str]   # why this classification

    # ── Specialist results ────────────────────────────────────────────────────
    # summary agent
    tldr:             Optional[str]        # one sentence summary
    summary:          Optional[str]        # paragraph summary
    key_contributions: Optional[list[str]] # bullet list of contributions

    # state of the art agent
    sota_summary:  Optional[str]       # overview of the field
    related_works: Optional[list[dict]] # [{"title", "authors", "contribution"}]
    field_position: Optional[str]      # where this paper sits in the landscape

    # methodology agent
    methodology:     Optional[str]       # approach description
    architecture:    Optional[str]       # model/system architecture
    datasets:        Optional[list[str]] # datasets used
    training_setup:  Optional[str]       # training details
    evaluation_setup: Optional[str]      # how evaluation was done

    # results agent
    results:     Optional[str]        # main findings
    metrics:     Optional[list[dict]] # [{"metric", "value", "dataset"}]
    benchmarks:  Optional[list[str]]  # benchmark comparisons
    limitations: Optional[list[str]]  # stated limitations
    ablations:   Optional[str]        # ablation study summary

    # replication agent (research papers only)
    replication_guide:  Optional[str]       # step by step guide
    replication_source: Optional[str]       # "official_repo" | "paper_description"
    github_url:         Optional[str]       # found GitHub URL if any
    dependencies:       Optional[list[str]] # required packages

    # ── Synthesis ─────────────────────────────────────────────────────────────
    final_report:    Optional[str]        # complete structured report
    report_sections: Optional[list[str]]  # ordered section names

    # ── Observability ─────────────────────────────────────────────────────────
    traces: list[dict]   # one entry per agent call