"""
Shared helper functions used across all Paper Insight agents.
Imported by: summary_agent, sota_agent, methodology_agent,
             results_agent, replication_agent
"""

import base64
from pathlib import Path


def format_chunks(chunks: list[dict]) -> str | list[dict]:
    """
    Format retrieved chunks into content for an LLM prompt.

    Returns a plain string when every chunk is text-only — byte-identical
    to the pre-multimodal behaviour. Returns a list of Anthropic content
    blocks (text + table HTML + images) when any chunk carries a table or
    figure, so the model grounds its answer on the real content instead of
    the (lossy) retrieval description that chunk was matched on.
    """
    if all(c.get("modality", "text") == "text" for c in chunks):
        parts = []
        for c in chunks:
            parts.append(f"[Section: {c['section']} | Page {c['page']}]\n{c['text']}")
        return "\n\n---\n\n".join(parts)

    blocks: list[dict] = []
    for i, c in enumerate(chunks):
        if i > 0:
            blocks.append({"type": "text", "text": "\n\n---\n\n"})

        blocks.append({
            "type": "text",
            "text": f"[Section: {c['section']} | Page {c['page']}]\n{c['text']}",
        })

        for html in c.get("tables_html", []):
            blocks.append({"type": "text", "text": f"\n\n[Table]\n{html}"})

        for path, media_type in zip(c.get("image_paths", []), c.get("image_media_types", [])):
            try:
                data = base64.b64encode(Path(path).read_bytes()).decode("utf-8")
            except OSError:
                continue
            blocks.append({
                "type":   "image",
                "source": {"type": "base64", "media_type": media_type, "data": data},
            })

    return blocks


def build_user_content(
    prefix:     str,
    chunks:     list[dict],
    max_images: int = 6,
) -> str | list[dict]:
    """
    Build the `content` value for a Claude user message from a prefix
    string and retrieved chunks.

    Returns a plain string (`f"{prefix}\\n\\n{context}"`, matching every
    agent's original prompt shape) when no chunk carries a table/image.
    Returns a list of content blocks otherwise — image blocks capped at
    `max_images` to bound cost/latency on figure-heavy papers, dropping
    excess images while keeping their sibling text/table blocks.
    """
    formatted = format_chunks(chunks)

    if isinstance(formatted, str):
        return f"{prefix}\n\n{formatted}"

    blocks: list[dict] = [{"type": "text", "text": prefix}]
    image_count = 0
    for block in formatted:
        if block["type"] == "image":
            if image_count >= max_images:
                continue
            image_count += 1
        blocks.append(block)

    return blocks


def extract_section(text: str, header: str) -> str:
    """Extract content after a header until the next header."""
    idx = text.find(header)
    if idx == -1:
        return text.strip()
    start = idx + len(header)
    headers = [
        "TL;DR:", "Summary:", "Key contributions:",
        "Field overview:", "Key prior works:", "Research gap:",
        "This paper's position:",
        "Methodology:", "Architecture:", "Datasets:",
        "Training setup:", "Evaluation setup:",
        "Main results:", "Metrics:", "Benchmark comparisons:",
        "Limitations:", "Ablations:",
    ]
    end = len(text)
    for h in headers:
        if h == header:
            continue
        i = text.find(h, start)
        if i > start:
            end = min(end, i)
    return text[start:end].strip()


def extract_bullets(text: str, header: str) -> list[str]:
    """Extract bullet points after a header."""
    section = extract_section(text, header)
    bullets = []
    for line in section.split("\n"):
        line = line.strip()
        if line.startswith(("- ", "• ", "* ")):
            bullets.append(line[2:].strip())
        elif line.startswith(tuple(f"{i}." for i in range(1, 10))):
            bullets.append(line[2:].strip())
    return bullets if bullets else [section]
