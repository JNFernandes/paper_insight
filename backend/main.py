"""
Paper Insight — CLI entry point.

Usage:
    python main.py --pdf data/1706.03762.pdf
    python main.py --url https://arxiv.org/abs/1706.03762
    python main.py --pdf data/1706.03762.pdf --output report.md
    python main.py --pdf data/1706.03762.pdf --use-cache
"""

import asyncio
import sys
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))

from graph.pipeline import pipeline
from graph.state import PaperState
from tools.ingestion import _make_paper_id
from tools.vector_store import VectorStore
from tools.store_singleton import set_store
from tracing.logger import print_traces


async def analyse(
    pdf_path:  str | None = None,
    url:       str | None = None,
    output:    str | None = None,
    use_cache: bool = False,
) -> dict:

    if not pdf_path and not url:
        print("Error: provide --pdf or --url")
        sys.exit(1)

    # initialise vector store globally
    store = VectorStore()
    set_store(store)

    # determine paper_id
    if pdf_path:
        paper_id    = _make_paper_id(Path(pdf_path).stem)
        paper_title = Path(pdf_path).stem.replace("_", " ")
    else:
        paper_id    = _make_paper_id(url.split("/")[-1].replace(".pdf", ""))
        paper_title = "Paper from arxiv"

    # clear cache if not using it
    if not use_cache and store.paper_exists(paper_id):
        print(f"  Clearing existing index for: {paper_id}")
        store.delete_paper(paper_id)

    initial_state: PaperState = {
        "paper_id":              paper_id,
        "paper_title":           paper_title,
        "paper_text":            "",
        "pdf_path":              pdf_path,
        "source_url":            url,
        "chunks_indexed":        False,
        "chunk_count":           0,
        "image_count":           0,
        "table_count":           0,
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

    print(f"\nPaper Insight")
    print(f"  Source:   {pdf_path or url}")
    print(f"  Paper ID: {paper_id}")
    print("─" * 60)

    result = await pipeline.ainvoke(initial_state)

    print("\n" + "─" * 60)

    report = result.get("final_report", "No report generated.")
    print(report)

    if output:
        Path(output).write_text(report, encoding="utf-8")
        print(f"\nReport saved to: {output}")

    print_traces(result["traces"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Paper Insight — AI research paper analyser")
    parser.add_argument("--pdf",       help="Path to local PDF file")
    parser.add_argument("--url",       help="arxiv URL")
    parser.add_argument("--output",    help="Save report to this file")
    parser.add_argument("--use-cache", action="store_true",
                        help="Re-use existing vector index")
    args = parser.parse_args()

    asyncio.run(analyse(
        pdf_path  = args.pdf,
        url       = args.url,
        output    = args.output,
        use_cache = args.use_cache,
    ))