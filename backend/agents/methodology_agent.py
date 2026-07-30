"""
Methodology agent — extracts the technical approach in detail.

Extracts:
    - Core methodology and approach
    - Model/system architecture with specifics
    - Datasets used (training and evaluation)
    - Training setup (hyperparameters, hardware, duration)
    - Evaluation setup (metrics, protocols)
"""

import time
from dotenv import load_dotenv
import anthropic
from tracing.logger import make_trace
from agents.helpers import build_user_content, extract_section, extract_bullets
from tools.store_singleton import get_store

load_dotenv()
client = anthropic.AsyncAnthropic()

SYSTEM_PROMPT = """You are an expert at extracting technical methodology from research papers.

Given excerpts from a paper's methodology, model, and experimental sections, extract:

1. Methodology: Core approach — what technique or idea is being used?
2. Architecture: Specific model or system design details (layers, dimensions, components)
3. Datasets: All datasets mentioned for training and evaluation
4. Training setup: Hardware, optimiser, learning rate, batch size, epochs, duration
5. Evaluation setup: Metrics used and evaluation protocol

Be precise — extract exact numbers, names, and specifications mentioned in the text.
If something is not mentioned, write "Not specified in paper".

Format:

Methodology:
[description of the core approach]

Architecture:
[specific technical details]

Datasets:
- [dataset name]: [brief description and size if mentioned]

Training setup:
[hardware, optimiser, hyperparameters]

Evaluation setup:
[metrics and evaluation protocol]"""


async def methodology_agent(state: dict) -> dict:
    """
    Extracts technical methodology, architecture, and experimental setup.

    Reads:  state["paper_id"] (for RAG), state["paper_type"]
    Writes: state["methodology"], state["architecture"],
            state["datasets"], state["training_setup"],
            state["evaluation_setup"]
    """
    start    = time.time()
    store    = get_store()
    paper_id = state["paper_id"]

    try:
        chunks = store.query_multiple(
            paper_id,
            queries = [
                "model architecture layers dimensions components",
                "training setup hyperparameters optimiser learning rate batch size",
                "dataset training evaluation benchmark",
                "methodology approach technique proposed method",
                "evaluation metrics protocol experimental setup",
            ],
            n_each = 3,
        )
        chunks  = [c for c in chunks if "reference" not in c["section"].lower()][:10]
        content = build_user_content("Extract the methodology:", chunks)

        response = await client.messages.create(
            model      = "claude-sonnet-4-6",
            max_tokens = 1200,
            system     = SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": content}],
        )
        text   = response.content[0].text
        tokens = response.usage.input_tokens + response.usage.output_tokens

        methodology      = extract_section(text, "Methodology:")
        architecture     = extract_section(text, "Architecture:")
        datasets_text    = extract_section(text, "Datasets:")
        training_setup   = extract_section(text, "Training setup:")
        evaluation_setup = extract_section(text, "Evaluation setup:")

        datasets = []
        for line in datasets_text.split("\n"):
            line = line.strip()
            if line.startswith("- "):
                datasets.append(line[2:].strip())
        if not datasets and datasets_text:
            datasets = [datasets_text]

        trace = make_trace(
            "methodology_agent", "ok", start,
            tokens   = tokens,
            metadata = {"chunks_used": len(chunks), "datasets_found": len(datasets)}
        )
        print(f"  Methodology agent: {len(datasets)} datasets found ({tokens} tokens)")

        return {
            **state,
            "methodology":      methodology,
            "architecture":     architecture,
            "datasets":         datasets,
            "training_setup":   training_setup,
            "evaluation_setup": evaluation_setup,
            "traces": state["traces"] + [trace],
        }

    except Exception as e:
        trace = make_trace("methodology_agent", "error", start, error=str(e))
        print(f"  Methodology agent failed: {e}")
        return {
            **state,
            "methodology":      None,
            "architecture":     None,
            "datasets":         [],
            "training_setup":   None,
            "evaluation_setup": None,
            "traces": state["traces"] + [trace],
        }