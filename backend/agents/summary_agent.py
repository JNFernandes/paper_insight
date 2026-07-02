"""
Summary agent — produces a TL;DR, paragraph summary, and key contributions.

Uses RAG: retrieves chunks from the abstract, introduction,
and conclusion sections — the parts most likely to contain
the paper's core claims and contributions.
"""

import time
from dotenv import load_dotenv
import anthropic
from tracing.logger import make_trace
from agents.helpers import format_chunks, extract_section, extract_bullets
from tools.store_singleton import get_store

load_dotenv()
client = anthropic.AsyncAnthropic()

SYSTEM_PROMPT = """You are an expert research paper analyst.

Given excerpts from a research paper, produce:

1. TL;DR: One sentence capturing the core idea (max 30 words)
2. Summary: 2-3 paragraph overview covering what the paper does,
   why it matters, and what it achieves
3. Key contributions: 3-5 bullet points of the main contributions

Be specific — use actual numbers, model names, and results from the paper.
Do not invent facts not present in the provided text.

Format your response as:

TL;DR: [one sentence]

Summary:
[2-3 paragraphs]

Key contributions:
- [contribution 1]
- [contribution 2]
- [contribution 3]"""


async def summary_agent(state: dict) -> dict:
    """
    Produces TL;DR, summary, and key contributions.

    Reads:  state["paper_id"] (for RAG), state["paper_type"]
    Writes: state["tldr"], state["summary"], state["key_contributions"]
    """
    start    = time.time()
    store    = get_store()
    paper_id = state["paper_id"]

    try:
        chunks = store.query_multiple(
            paper_id,
            queries = [
                "main contribution and key idea of this paper",
                "what problem does this paper solve",
                "what are the main results and findings",
            ],
            n_each = 3,
        )

        # exclude references section
        chunks = [c for c in chunks if "reference" not in c["section"].lower()][:8]
        context = format_chunks(chunks)

        paper_type = state.get("paper_type", "research")
        prompt = f"Paper type: {paper_type}\n\nExcerpts:\n\n{context}"

        response = await client.messages.create(
            model      = "claude-sonnet-4-6",
            max_tokens = 1024,
            system     = SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": prompt}],
        )
        text   = response.content[0].text
        tokens = response.usage.input_tokens + response.usage.output_tokens

        tldr          = extract_section(text, "TL;DR:")
        summary       = extract_section(text, "Summary:")
        contributions = extract_bullets(text, "Key contributions:")

        trace = make_trace(
            "summary_agent", "ok", start,
            tokens   = tokens,
            metadata = {"chunks_used": len(chunks)}
        )
        print(f"  Summary agent: done ({len(chunks)} chunks, {tokens} tokens)")

        return {
            **state,
            "tldr":              tldr,
            "summary":           summary,
            "key_contributions": contributions,
            "traces":            state["traces"] + [trace],
        }

    except Exception as e:
        trace = make_trace("summary_agent", "error", start, error=str(e))
        print(f"  Summary agent failed: {e}")
        return {
            **state,
            "tldr":              None,
            "summary":           None,
            "key_contributions": [],
            "traces":            state["traces"] + [trace],
        }