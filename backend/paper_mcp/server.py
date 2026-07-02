"""
Paper Insight MCP Server — using FastMCP.

Exposes three tools over SSE transport:
    fetch_paper     extract metadata + PDF URL from any academic page
    download_pdf    download PDF to local disk
    search_arxiv    search arxiv by keyword

Run with:
    python mcp/server.py

Server starts at http://localhost:8001/sse
"""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
from mcp.server.fastmcp import FastMCP

# add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from paper_mcp.fetchers.arxiv   import ArxivFetcher
from paper_mcp.fetchers.acl     import AclFetcher
from paper_mcp.fetchers.generic import GenericFetcher

# ── Setup ──────────────────────────────────────────────────────────────────────

mcp = FastMCP("paper-insight")

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

FETCHERS = [
    ArxivFetcher(),
    AclFetcher(),
    GenericFetcher(),   # always last — handles everything
]


def get_fetcher(url: str):
    for fetcher in FETCHERS:
        if fetcher.can_handle(url):
            return fetcher
    return FETCHERS[-1]


# ── Tools ──────────────────────────────────────────────────────────────────────

@mcp.tool()
async def fetch_paper(url: str) -> dict:
    """
    Extract metadata and PDF URL from any academic paper page.

    Supports arxiv, ACL Anthology, NeurIPS, ICML, ICLR/OpenReview,
    Semantic Scholar, and any page with standard academic meta tags.

    Args:
        url: URL of the academic paper page

    Returns:
        dict with title, authors, abstract, pdf_url, source, year
    """
    fetcher = get_fetcher(url)
    try:
        meta = await fetcher.fetch(url)
        return {
            "title":    meta.title,
            "authors":  meta.authors,
            "abstract": meta.abstract,
            "pdf_url":  meta.pdf_url,
            "source":   meta.source,
            "url":      meta.url,
            "year":     meta.year,
            "venue":    meta.venue,
        }
    except Exception as e:
        return {"error": str(e), "url": url}


@mcp.tool()
async def download_pdf(url: str, filename: str = "") -> dict:
    """
    Download a PDF file to local disk.

    Args:
        url:      direct URL to the PDF file
        filename: optional filename to save as (without .pdf extension)

    Returns:
        dict with path, filename, size_kb, url
    """
    if not filename:
        filename = url.split("/")[-1].replace(".pdf", "")
        filename = "".join(
            c if c.isalnum() or c in "-_." else "_"
            for c in filename
        )

    save_path = DATA_DIR / f"{filename}.pdf"

    try:
        async with httpx.AsyncClient(
            timeout          = 60,
            follow_redirects = True,
            headers          = {"User-Agent": "PaperInsight/1.0"},
        ) as client:
            response = await client.get(url)
            response.raise_for_status()
            save_path.write_bytes(response.content)

        return {
            "path":     str(save_path),
            "filename": save_path.name,
            "size_kb":  len(response.content) // 1024,
            "url":      url,
        }
    except Exception as e:
        return {"error": str(e), "url": url}


@mcp.tool()
async def search_arxiv(
    query:       str,
    max_results: int = 5,
    category:    str = "",
) -> list[dict]:
    """
    Search arxiv for papers by keyword, title, or author.

    Args:
        query:       search query — title, keywords, or author name
        max_results: maximum number of results to return (default 5)
        category:    arxiv category filter e.g. cs.CL, cs.LG, stat.ML

    Returns:
        list of dicts with title, authors, abstract, url, year
    """
    search_query = f"all:{query}"
    if category:
        search_query = f"cat:{category} AND all:{query}"

    NS = {"atom": "http://www.w3.org/2005/Atom"}

    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                "http://export.arxiv.org/api/query",
                params={
                    "search_query": search_query,
                    "max_results":  max_results,
                    "sortBy":       "relevance",
                },
            )
            response.raise_for_status()

        root    = ET.fromstring(response.text)
        entries = root.findall("atom:entry", NS)

        results = []
        for entry in entries:
            title    = (entry.findtext("atom:title",   "", NS) or "").strip()
            abstract = (entry.findtext("atom:summary", "", NS) or "").strip()
            year     = (entry.findtext("atom:published", "", NS) or "")[:4]
            authors  = [
                a.findtext("atom:name", "", NS).strip()
                for a in entry.findall("atom:author", NS)
            ]
            abs_url = ""
            for link in entry.findall("atom:link", NS):
                if link.get("rel") == "alternate":
                    abs_url = link.get("href", "")
                    break

            results.append({
                "title":    title,
                "authors":  authors,
                "abstract": abstract[:300] + "..." if len(abstract) > 300 else abstract,
                "url":      abs_url,
                "year":     year,
            })

        return results

    except Exception as e:
        return [{"error": str(e), "query": query}]


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    print("Paper Insight MCP Server")
    print("  Tools:  fetch_paper, download_pdf, search_arxiv")
    print("  SSE:    http://localhost:8001/sse")
    print()
    uvicorn.run(mcp.sse_app(), host="127.0.0.1", port=8001)
