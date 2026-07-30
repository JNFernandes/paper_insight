"""
Chunk summarizer for Paper Insight.

For chunks that contain tables or figures, produces a compact,
retrieval-optimized text description via Claude vision. This description
is what gets embedded for retrieval (tools/vector_store.py::index_paper) —
the raw table HTML / image bytes are stored separately and only
reconstructed for the specialist agents at generation time
(agents/helpers.py::format_chunks), since a lossy description is a better
match target than raw HTML/base64, but a worse grounding source.
"""

import os
from dotenv import load_dotenv
import anthropic

load_dotenv()
client = anthropic.AsyncAnthropic()

SUMMARY_MODEL = "claude-haiku-4-5-20251001"   # same model string as agents/classifier.py

SYSTEM_PROMPT = """You are generating a compact, searchable description of one \
excerpt from a research paper that contains a table and/or figure. This \
description will be embedded and used to match user queries during retrieval \
— it will NOT be shown to the end user, and will NOT be the only content the \
final answer is grounded in (the raw table/image accompanies it separately).

Describe, densely and factually:
- What the table/figure actually shows: metric names, column/row/axis labels, \
specific numbers or trends visible in it
- The key claims in the surrounding text
- Terms a researcher might search for to find this content

Do not invent numbers or details you cannot actually see. Do not narrate or \
add commentary. Keep it under 200 words."""


async def summarize_chunk(
    raw_text:    str,
    tables_html: list[str],
    images:      list[dict],
) -> str:
    """
    Produce a retrieval-optimized summary of a chunk containing tables/images.

    Args:
        raw_text:    the chunk's surrounding prose text
        tables_html: HTML markup for each table in the chunk
        images:      list of {"base64": str, "media_type": str} per image

    Returns:
        a compact text description — the embedding target for this chunk.
        Falls back to a plain-text description on API failure so a single
        chunk's summary call never aborts the whole ingestion.
    """
    content: list[dict] = []

    for img in images:
        content.append({
            "type": "image",
            "source": {
                "type":       "base64",
                "media_type": img["media_type"],
                "data":       img["base64"],
            },
        })

    prompt_text = f"TEXT:\n{raw_text.strip()}"
    if tables_html:
        tables_block = "\n\n".join(tables_html)
        prompt_text += f"\n\nTABLES (HTML):\n{tables_block}"
    prompt_text += (
        "\n\nDescribe the table(s)/figure(s) above and the surrounding text "
        "for search retrieval, per the instructions."
    )
    content.append({"type": "text", "text": prompt_text})

    try:
        response = await client.messages.create(
            model      = SUMMARY_MODEL,
            max_tokens = 500,
            system     = SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": content}],
        )
        return response.content[0].text.strip()

    except Exception as e:
        print(f"  Chunk summary failed, falling back to raw text: {e}")
        fallback = raw_text.strip()
        if tables_html:
            fallback += " [table data present]"
        if images:
            fallback += " [figure present]"
        return fallback
