"""
PDF ingestion pipeline for Paper Insight.

Two steps:
    1. Extract    — partition PDF into text/table/image elements
    2. Chunk      — group elements into semantic chunks, summarising any
                    chunk that carries a table or figure so retrieval can
                    match against a dense description of its actual content

Uses Unstructured (`partition_pdf`, hi-res strategy) for extraction —
preserves table structure as HTML and extracts figures as images,
instead of PyMuPDF's flat text-only extraction. Table structure inference
and image extraction both come from this one call.

Chunk strategy:
    `chunk_by_title` groups elements by section (semantic, not char-count),
    capped at ~3000 chars per chunk. Chunks with no table/image embed their
    own text; chunks with a table/image embed an AI-generated description
    of that table/image instead (see tools/chunk_summarizer.py) — the raw
    table HTML / image bytes are kept on the Chunk for grounding specialist
    agents at generation time, not for the embedding itself.
"""

import asyncio
import hashlib
import os
import platform
import re
import shutil
from pathlib import Path
from dataclasses import dataclass, field

from tools.chunk_summarizer import summarize_chunk


# ── Constants ─────────────────────────────────────────────────────────────────

CHUNK_MAX_CHARACTERS       = 3000   # hard cap per chunk
CHUNK_NEW_AFTER_N_CHARS    = 2400   # start a new chunk after this many chars
CHUNK_COMBINE_UNDER_N_CHARS = 500   # merge tiny text-only chunks with neighbours
MIN_CHUNK_LEN               = 100   # discard text-only chunks shorter than this

# element categories that hold table/image content rather than prose
_TABLE_CATEGORY = "Table"
_IMAGE_CATEGORY = "Image"
_TITLE_CATEGORY = "Title"


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """A single semantic chunk ready for embedding."""
    text:        str                              # raw chunk text (prose only)
    paper_id:    str
    chunk_idx:   int
    page:        int
    section:     str
    metadata:    dict = field(default_factory=dict)
    embed_text:  str  = ""                         # what actually gets embedded
    modality:    str  = "text"                     # "text" | "table" | "image" | "mixed"
    tables_html: list = field(default_factory=list) # HTML per table in this chunk
    images:      list = field(default_factory=list) # [{"base64": str, "media_type": str}, ...]

    @property
    def id(self) -> str:
        return f"{self.paper_id}_chunk_{self.chunk_idx}"


@dataclass
class Paper:
    """Extracted paper ready for chunking."""
    paper_id:  str
    title:     str
    full_text: str
    pages:     list[dict]   # [{"page": int, "text": str}]
    metadata:  dict = field(default_factory=dict)
    _elements: list = field(default_factory=list, repr=False)  # raw unstructured elements


# ── PDF extraction ────────────────────────────────────────────────────────────

def _ensure_poppler_tesseract_on_path() -> None:
    """
    On Windows, a winget-installed poppler/tesseract don't land on PATH
    until whatever process launched this one is restarted — a new terminal
    tab inherits the same stale cached environment as its parent. Fall back
    to their known winget install locations so partition_pdf's hi-res
    strategy (which shells out to pdftoppm/tesseract) works without
    requiring that restart. No-op if they're already resolvable, or on
    any other OS.
    """
    if platform.system() != "Windows":
        return

    candidates = []

    if shutil.which("tesseract") is None:
        candidates.append(Path(r"C:\Program Files\Tesseract-OCR"))

    if shutil.which("pdftoppm") is None:
        winget_packages = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
        if winget_packages.exists():
            for bin_dir in winget_packages.glob("oschwartz10612.Poppler_*/poppler-*/Library/bin"):
                candidates.append(bin_dir)
                break

    for path in candidates:
        if path.exists() and str(path) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = str(path) + os.pathsep + os.environ.get("PATH", "")


def extract_pdf(pdf_path: str | Path) -> Paper:
    """
    Extract text, tables, and images from a PDF using Unstructured
    (hi-res strategy — layout-model-backed, with table structure inference
    and image extraction).

    Args:
        pdf_path: path to the PDF file

    Returns:
        Paper with full text, per-page text, and the raw element list
        (used by chunk_paper() — avoids re-running the slow hi-res partition)

    Raises:
        ImportError if unstructured[all-docs] not installed
        FileNotFoundError if PDF doesn't exist
        ValueError if PDF is empty or unreadable
    """
    try:
        from unstructured.partition.pdf import partition_pdf
    except ImportError:
        raise ImportError(
            "unstructured[all-docs] not installed. Run: "
            "pip install \"unstructured[all-docs]\" "
            "(also needs poppler + tesseract system binaries)"
        )

    _ensure_poppler_tesseract_on_path()

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    paper_id = _make_paper_id(pdf_path.stem)

    elements = partition_pdf(
        filename                   = str(pdf_path),
        strategy                   = "hi_res",
        infer_table_structure      = True,
        extract_image_block_types  = ["Image"],
        extract_image_block_to_payload = True,
    )

    if not elements:
        raise ValueError(f"Could not extract text from PDF: {pdf_path}")

    # full_text: prose only — tables/images excluded so classifier's
    # state["paper_text"][:3000] slice stays clean prose, unchanged
    prose_elements   = [e for e in elements if e.category not in (_TABLE_CATEGORY, _IMAGE_CATEGORY) and e.text]
    full_text_parts  = [e.text for e in prose_elements]
    full_text        = "\n\n".join(full_text_parts)

    if not full_text.strip():
        raise ValueError(f"Could not extract text from PDF: {pdf_path}")

    # pages: group prose text by page number
    pages_map: dict[int, list[str]] = {}
    for e in prose_elements:
        page_num = getattr(e.metadata, "page_number", None) or 1
        pages_map.setdefault(page_num, []).append(e.text)
    pages = [
        {"page": page_num, "text": "\n".join(texts)}
        for page_num, texts in sorted(pages_map.items())
    ]

    # title: first Title-category element, else heuristic fallback
    title_el = next((e for e in elements if e.category == _TITLE_CATEGORY and e.text.strip()), None)
    title    = title_el.text.strip() if title_el else _extract_title(full_text)

    image_count = sum(1 for e in elements if e.category == _IMAGE_CATEGORY)
    table_count = sum(1 for e in elements if e.category == _TABLE_CATEGORY)

    paper = Paper(
        paper_id  = paper_id,
        title     = title,
        full_text = full_text,
        pages     = pages,
        metadata  = {
            "filename":    pdf_path.name,
            "page_count":  len(pages),
            "char_count":  len(full_text),
            "image_count": image_count,
            "table_count": table_count,
        },
        _elements = elements,
    )
    return paper


def extract_from_url(url: str, save_dir: str | Path = "data") -> Paper:
    """
    Download a PDF from a URL and extract it.
    Handles arxiv URLs automatically (converts abs to pdf URL).

    Args:
        url:      direct PDF URL or arxiv abstract URL
        save_dir: directory to save the downloaded PDF

    Returns:
        Paper with extracted text
    """
    import requests

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # handle arxiv URLs — convert abstract to PDF URL
    pdf_url = _normalise_arxiv_url(url)

    # download
    response = requests.get(pdf_url, timeout=60, headers={
        "User-Agent": "paper-insight/1.0 (research tool)"
    })
    response.raise_for_status()

    # save to disk
    filename = _url_to_filename(pdf_url)
    pdf_path = save_dir / filename
    pdf_path.write_bytes(response.content)
    print(f"  Downloaded: {filename} ({len(response.content) // 1024}KB)")

    return extract_pdf(pdf_path)


# ── Chunking ──────────────────────────────────────────────────────────────────

async def chunk_paper(paper: Paper, max_concurrent_summaries: int = 5) -> list[Chunk]:
    """
    Group a paper's elements into semantic chunks, ready for embedding.

    Chunks with no table/image embed their own text. Chunks that carry a
    table or figure get an AI-generated retrieval description as their
    embed target (tools/chunk_summarizer.py) — the raw table HTML / image
    bytes stay on the Chunk for specialist agents to ground on later.

    Args:
        paper: extracted Paper object (must have ._elements from extract_pdf)
        max_concurrent_summaries: cap on concurrent summarizer calls, to
            bound rate-limit exposure on figure-heavy papers

    Returns:
        list of Chunk objects ready for embedding
    """
    from unstructured.chunking.title import chunk_by_title

    raw_chunks = chunk_by_title(
        paper._elements,
        max_characters              = CHUNK_MAX_CHARACTERS,
        new_after_n_chars           = CHUNK_NEW_AFTER_N_CHARS,
        combine_text_under_n_chars  = CHUNK_COMBINE_UNDER_N_CHARS,
    )

    # Pass 1: split each chunk's elements into prose / tables / images,
    # tracking the current section (persists until the next Title element)
    prepared = []
    current_section = "preamble"

    for raw_chunk in raw_chunks:
        orig_elements = raw_chunk.metadata.orig_elements or []

        if orig_elements and orig_elements[0].category == _TITLE_CATEGORY:
            current_section = orig_elements[0].text.strip().lower()

        text_parts  = []
        tables_html = []
        images      = []

        for el in orig_elements:
            if el.category == _TABLE_CATEGORY:
                html = getattr(el.metadata, "text_as_html", None)
                tables_html.append(html if html else el.text)
            elif el.category == _IMAGE_CATEGORY:
                b64  = getattr(el.metadata, "image_base64", None)
                mime = getattr(el.metadata, "image_mime_type", None)
                if b64 and mime:
                    images.append({"base64": b64, "media_type": mime})
            elif el.text:
                text_parts.append(el.text)

        text = "\n".join(text_parts).strip()

        if not text and not tables_html and not images:
            continue
        if not tables_html and not images and len(text) < MIN_CHUNK_LEN:
            continue

        page = getattr(raw_chunk.metadata, "page_number", None)
        if not page and orig_elements:
            page = getattr(orig_elements[0].metadata, "page_number", None)
        page = page or 1

        if images and tables_html:
            modality = "mixed"
        elif images:
            modality = "image"
        elif tables_html:
            modality = "table"
        else:
            modality = "text"

        prepared.append({
            "text":        text,
            "section":     current_section,
            "page":        page,
            "tables_html": tables_html,
            "images":      images,
            "modality":    modality,
        })

    # Pass 2: embed_text — the chunk's own text for text-only chunks,
    # an AI-generated description for chunks carrying a table/image
    semaphore = asyncio.Semaphore(max_concurrent_summaries)

    async def get_embed_text(item: dict) -> str:
        if item["modality"] == "text":
            return item["text"]
        async with semaphore:
            return await summarize_chunk(item["text"], item["tables_html"], item["images"])

    embed_texts = await asyncio.gather(*(get_embed_text(item) for item in prepared))

    # Pass 3: build Chunk objects
    chunks = []
    for idx, (item, embed_text) in enumerate(zip(prepared, embed_texts)):
        chunks.append(Chunk(
            text        = item["text"],
            paper_id    = paper.paper_id,
            chunk_idx   = idx,
            page        = item["page"],
            section     = item["section"],
            embed_text  = embed_text,
            modality    = item["modality"],
            tables_html = item["tables_html"],
            images      = item["images"],
            metadata    = {
                "title":       paper.title,
                "section":     item["section"],
                "page":        item["page"],
                "modality":    item["modality"],
                "has_table":   bool(item["tables_html"]),
                "has_image":   bool(item["images"]),
                "table_count": len(item["tables_html"]),
                "image_count": len(item["images"]),
            },
        ))

    if not chunks:
        print("  Warning: chunk_paper produced 0 chunks")

    n_media = sum(1 for c in chunks if c.modality != "text")
    print(f"  Chunked: {len(chunks)} chunks ({n_media} with tables/figures)")

    return chunks


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_title(full_text: str) -> str:
    """Extract paper title from the first few lines."""
    lines = [l.strip() for l in full_text.split('\n')[:10] if l.strip()]
    # title is usually the longest line in the first 5 non-empty lines
    candidates = [l for l in lines[:5] if 10 < len(l) < 200]
    return candidates[0] if candidates else "Unknown title"


def _make_paper_id(stem: str) -> str:
    """Generate a stable paper ID from the filename."""
    clean = re.sub(r'[^a-zA-Z0-9]', '_', stem)[:40]
    h     = hashlib.md5(stem.encode()).hexdigest()[:6]
    return f"{clean}_{h}"


def _normalise_arxiv_url(url: str) -> str:
    """Convert arxiv abstract URL to PDF URL."""
    # https://arxiv.org/abs/1706.03762 → https://arxiv.org/pdf/1706.03762
    url = url.strip()
    if 'arxiv.org/abs/' in url:
        url = url.replace('/abs/', '/pdf/')
        if not url.endswith('.pdf'):
            url += '.pdf'
    return url


def _url_to_filename(url: str) -> str:
    """Convert URL to a safe filename."""
    name = url.split('/')[-1]
    if not name.endswith('.pdf'):
        name = hashlib.md5(url.encode()).hexdigest()[:8] + '.pdf'
    return name
