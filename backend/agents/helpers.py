"""
Shared helper functions used across all Paper Insight agents.
Imported by: summary_agent, sota_agent, methodology_agent,
             results_agent, replication_agent
"""


def format_chunks(chunks: list[dict]) -> str:
    """Format retrieved chunks into a readable string for LLM prompts."""
    parts = []
    for c in chunks:
        parts.append(f"[Section: {c['section']} | Page {c['page']}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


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