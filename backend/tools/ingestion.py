"""
PDF ingestion pipeline for Paper Insight.

Two steps:
    1. Extract    — read PDF pages, clean text, identify sections
    2. Chunk      — split into overlapping chunks with metadata

Uses PyMuPDF (fitz) for extraction — handles academic PDFs well,
preserves text order across columns, strips headers/footers.

Chunk strategy:
    size    400 tokens (~1600 chars) — enough context per chunk
    overlap 50 tokens (~200 chars)  — preserves continuity at boundaries
    metadata: page number, estimated section, chunk index, paper_id
"""

import re
import hashlib
from pathlib import Path
from dataclasses import dataclass, field


# ── Constants ─────────────────────────────────────────────────────────────────

CHUNK_SIZE    = 1600   # chars (~400 tokens at ~4 chars/token)
CHUNK_OVERLAP = 200    # chars overlap between adjacent chunks
MIN_CHUNK_LEN = 100    # discard chunks shorter than this

# Common section headers in academic papers
SECTION_PATTERNS = [
    r'^abstract$',
    r'^introduction$',
    r'^related work$',
    r'^background$',
    r'^methodology$',
    r'^method$',
    r'^approach$',
    r'^model$',
    r'^architecture$',
    r'^experiments?$',
    r'^experimental setup$',
    r'^results?$',
    r'^evaluation$',
    r'^discussion$',
    r'^conclusion$',
    r'^references$',
    r'^acknowledgements?$',
    r'^\d+\.?\s+\w+',   # numbered sections like "1. Introduction"
]

SECTION_RE = re.compile(
    '|'.join(SECTION_PATTERNS),
    re.IGNORECASE | re.MULTILINE
)


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    """A single text chunk ready for embedding."""
    text:      str
    paper_id:  str
    chunk_idx: int
    page:      int
    section:   str
    metadata:  dict = field(default_factory=dict)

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


# ── PDF extraction ────────────────────────────────────────────────────────────

def extract_pdf(pdf_path: str | Path) -> Paper:
    """
    Extract text from a PDF file using PyMuPDF.

    Args:
        pdf_path: path to the PDF file

    Returns:
        Paper with full text and per-page text

    Raises:
        ImportError if pymupdf not installed
        FileNotFoundError if PDF doesn't exist
        ValueError if PDF is empty or unreadable
    """
    try:
        import fitz   # PyMuPDF
    except ImportError:
        raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")

    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    paper_id = _make_paper_id(pdf_path.stem)
    pages    = []
    full_text_parts = []

    doc = fitz.open(str(pdf_path))

    if len(doc) == 0:
        raise ValueError(f"PDF has no pages: {pdf_path}")

    for page_num, page in enumerate(doc):
        # extract text preserving reading order
        text = page.get_text("text", sort=True)
        text = _clean_page_text(text)

        if text.strip():
            pages.append({"page": page_num + 1, "text": text})
            full_text_parts.append(text)

    doc.close()

    if not full_text_parts:
        raise ValueError(f"Could not extract text from PDF: {pdf_path}")

    full_text = "\n\n".join(full_text_parts)
    title     = _extract_title(full_text)

    return Paper(
        paper_id  = paper_id,
        title     = title,
        full_text = full_text,
        pages     = pages,
        metadata  = {
            "filename":   pdf_path.name,
            "page_count": len(pages),
            "char_count": len(full_text),
        }
    )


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

def chunk_paper(paper: Paper) -> list[Chunk]:
    """
    Split paper text into overlapping chunks with metadata.

    Strategy:
        - Split on section boundaries first (preserves semantic units)
        - Then split long sections into chunks with overlap
        - Each chunk tagged with page number and detected section

    Args:
        paper: extracted Paper object

    Returns:
        list of Chunk objects ready for embedding
    """
    chunks = []
    chunk_idx = 0

    # build a page map: char_offset → page number
    page_map = _build_page_map(paper.pages)

    # split into sections first
    sections = _split_into_sections(paper.full_text)

    for section_name, section_text in sections:
        # split long sections into chunks
        text_chunks = _split_text(section_text, CHUNK_SIZE, CHUNK_OVERLAP)

        for text in text_chunks:
            text = text.strip()
            if len(text) < MIN_CHUNK_LEN:
                continue

            # estimate page number from position in full text
            pos  = paper.full_text.find(text[:50])
            page = _lookup_page(pos, page_map) if pos >= 0 else 1

            chunks.append(Chunk(
                text      = text,
                paper_id  = paper.paper_id,
                chunk_idx = chunk_idx,
                page      = page,
                section   = section_name,
                metadata  = {
                    "title":   paper.title,
                    "section": section_name,
                    "page":    page,
                }
            ))
            chunk_idx += 1

    return chunks


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean_page_text(text: str) -> str:
    """Remove common PDF artefacts."""
    # remove hyphenation at line endings
    text = re.sub(r'-\n(\w)', r'\1', text)
    # collapse multiple newlines to double
    text = re.sub(r'\n{3,}', '\n\n', text)
    # remove isolated single characters on lines (page numbers, etc.)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    # normalise whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    return text.strip()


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


def _build_page_map(pages: list[dict]) -> list[tuple[int, int]]:
    """Build a map from character offset to page number."""
    page_map = []
    offset   = 0
    for p in pages:
        page_map.append((offset, p["page"]))
        offset += len(p["text"]) + 2   # +2 for the \n\n separator
    return page_map


def _lookup_page(char_offset: int, page_map: list[tuple[int, int]]) -> int:
    """Find which page a character offset falls on."""
    page = 1
    for offset, page_num in page_map:
        if char_offset >= offset:
            page = page_num
        else:
            break
    return page


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """
    Split text into (section_name, section_text) pairs.
    Falls back to treating the whole text as one section.
    """
    lines    = text.split('\n')
    sections = []
    current_name = "preamble"
    current_parts = []

    for line in lines:
        stripped = line.strip()
        if SECTION_RE.match(stripped) and len(stripped) < 80:
            if current_parts:
                sections.append((current_name, '\n'.join(current_parts)))
            current_name  = stripped.lower()
            current_parts = []
        else:
            current_parts.append(line)

    if current_parts:
        sections.append((current_name, '\n'.join(current_parts)))

    if not sections:
        sections = [("full_text", text)]

    return sections


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping chunks by character count."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start  = 0

    while start < len(text):
        end = start + chunk_size

        if end < len(text):
            # try to break at a sentence boundary
            boundary = text.rfind('. ', start, end)
            if boundary > start + chunk_size // 2:
                end = boundary + 1

        chunks.append(text[start:end])
        start = end - overlap

    return chunks