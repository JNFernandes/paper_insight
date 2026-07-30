"""
Results agent — extracts findings, metrics, benchmarks, and limitations.

Extracts:
    - Main results and findings
    - Specific metrics with values
    - Benchmark comparisons
    - Limitations and failure cases
    - Ablation study summary (if present)
"""

import time
from dotenv import load_dotenv
import anthropic
from tracing.logger import make_trace
from agents.helpers import build_user_content, extract_section, extract_bullets
from tools.store_singleton import get_store

load_dotenv()
client = anthropic.AsyncAnthropic()

SYSTEM_PROMPT = """You are an expert at extracting results and findings from research papers.

Given excerpts from a paper's results, experiments, and evaluation sections, extract:

1. Main results: What did the paper achieve? What are the headline numbers?
2. Metrics: Specific performance metrics with exact values
3. Benchmark comparisons: How does it compare to prior work?
4. Limitations: What are the stated limitations or failure cases?
5. Ablations: What ablation studies were done and what did they show?

Be precise — use exact numbers from the text.
If a section is not present, write "Not reported in paper".

Format:

Main results:
[2-3 sentences on key achievements]

Metrics:
- [metric name]: [value] on [dataset/benchmark]
- [metric name]: [value] on [dataset/benchmark]

Benchmark comparisons:
[how this compares to baselines and prior work]

Limitations:
- [limitation 1]
- [limitation 2]

Ablations:
[summary of ablation studies if present]"""


async def results_agent(state: dict) -> dict:
    """
    Extracts results, metrics, benchmarks, and limitations.

    Reads:  state["paper_id"] (for RAG)
    Writes: state["results"], state["metrics"],
            state["benchmarks"], state["limitations"],
            state["ablations"]
    """
    start    = time.time()
    store    = get_store()
    paper_id = state["paper_id"]

    try:
        chunks = store.query_multiple(
            paper_id,
            queries = [
                "results performance metrics scores BLEU accuracy",
                "comparison baseline state of the art outperforms",
                "limitations failure cases weaknesses future work",
                "ablation study component analysis",
            ],
            n_each = 3,
        )
        chunks  = [c for c in chunks if "reference" not in c["section"].lower()][:10]
        content = build_user_content("Extract the results:", chunks)

        response = await client.messages.create(
            model      = "claude-sonnet-4-6",
            max_tokens = 1200,
            system     = SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": content}],
        )
        text   = response.content[0].text
        tokens = response.usage.input_tokens + response.usage.output_tokens

        main_results    = extract_section(text, "Main results:")
        metrics_text    = extract_section(text, "Metrics:")
        benchmarks_text = extract_section(text, "Benchmark comparisons:")
        limitations     = extract_bullets(text, "Limitations:")
        ablations       = extract_section(text, "Ablations:")

        metrics = []
        for line in metrics_text.split("\n"):
            line = line.strip()
            if line.startswith("- "):
                metrics.append({"metric": line[2:].strip()})

        benchmarks = []
        for line in benchmarks_text.split("\n"):
            line = line.strip()
            if line and not line.startswith("["):
                benchmarks.append(line)

        trace = make_trace(
            "results_agent", "ok", start,
            tokens   = tokens,
            metadata = {
                "chunks_used":      len(chunks),
                "metrics_found":    len(metrics),
                "limitations_found": len(limitations),
            }
        )
        print(f"  Results agent: {len(metrics)} metrics, {len(limitations)} limitations ({tokens} tokens)")

        return {
            **state,
            "results":     main_results,
            "metrics":     metrics,
            "benchmarks":  benchmarks,
            "limitations": limitations,
            "ablations":   ablations,
            "traces": state["traces"] + [trace],
        }

    except Exception as e:
        trace = make_trace("results_agent", "error", start, error=str(e))
        print(f"  Results agent failed: {e}")
        return {
            **state,
            "results":     None,
            "metrics":     [],
            "benchmarks":  [],
            "limitations": [],
            "ablations":   None,
            "traces": state["traces"] + [trace],
        }