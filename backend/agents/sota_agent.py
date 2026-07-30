"""
State of the art agent — maps the research landscape around the paper.

Extracts:
    - Overview of the field before this paper
    - Key prior works cited and their contributions
    - Where this paper positions itself in the landscape
    - What gap it fills
"""

import time
from dotenv import load_dotenv
import anthropic
from tracing.logger import make_trace
from agents.helpers import build_user_content, extract_section, extract_bullets
from tools.store_singleton import get_store

load_dotenv()
client = anthropic.AsyncAnthropic()

SYSTEM_PROMPT = """You are an expert at analysing the research landscape of academic papers.

Given excerpts from a paper's related work, background, and introduction sections,
produce a clear state-of-the-art analysis covering:

1. Field overview: What is the research field and what was the state before this paper?
2. Key prior works: The most important related works cited (list 3-6 with brief descriptions)
3. Research gap: What problem or limitation did existing work fail to address?
4. Paper's position: How does this paper position itself relative to prior work?

Be specific — name actual papers, authors, and approaches mentioned in the text.
Do not invent citations not present in the provided excerpts.

Format:

Field overview:
[2-3 sentences describing the field]

Key prior works:
- [Author et al., Year]: [one sentence description]
- [Author et al., Year]: [one sentence description]

Research gap:
[1-2 sentences on what was missing]

This paper's position:
[1-2 sentences on how this paper addresses the gap]"""


async def sota_agent(state: dict) -> dict:
    """
    Maps the state of the art and related work landscape.

    Reads:  state["paper_id"] (for RAG)
    Writes: state["sota_summary"], state["related_works"],
            state["field_position"]
    """
    start    = time.time()
    store    = get_store()
    paper_id = state["paper_id"]

    try:
        chunks = store.query_multiple(
            paper_id,
            queries = [
                "related work prior approaches existing methods",
                "background previous work limitations of existing approaches",
                "comparison with baseline models state of the art",
            ],
            n_each = 4,
        )
        chunks  = [c for c in chunks if "reference" not in c["section"].lower()][:8]
        content = build_user_content("Analyse the research landscape:", chunks)

        response = await client.messages.create(
            model      = "claude-sonnet-4-6",
            max_tokens = 1024,
            system     = SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": content}],
        )
        text   = response.content[0].text
        tokens = response.usage.input_tokens + response.usage.output_tokens

        field_overview   = extract_section(text, "Field overview:")
        prior_works_text = extract_section(text, "Key prior works:")
        gap              = extract_section(text, "Research gap:")
        position         = extract_section(text, "This paper's position:")

        related_works = []
        for line in prior_works_text.split("\n"):
            line = line.strip()
            if line.startswith("- "):
                related_works.append({"citation": line[2:].strip()})

        sota_summary = f"{field_overview}\n\nGap: {gap}"

        trace = make_trace(
            "sota_agent", "ok", start,
            tokens   = tokens,
            metadata = {"chunks_used": len(chunks), "related_works": len(related_works)}
        )
        print(f"  SOTA agent: {len(related_works)} related works ({tokens} tokens)")

        return {
            **state,
            "sota_summary":  sota_summary,
            "related_works": related_works,
            "field_position": position,
            "traces": state["traces"] + [trace],
        }

    except Exception as e:
        trace = make_trace("sota_agent", "error", start, error=str(e))
        print(f"  SOTA agent failed: {e}")
        return {
            **state,
            "sota_summary":  None,
            "related_works": [],
            "field_position": None,
            "traces": state["traces"] + [trace],
        }