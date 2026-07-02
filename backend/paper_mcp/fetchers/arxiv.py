"""
Arxiv fetcher — extracts paper metadata and PDF URL from arxiv.

Handles:
    https://arxiv.org/abs/1706.03762
    https://arxiv.org/pdf/1706.03762
    https://arxiv.org/abs/1706.03762v7

Uses the arxiv API (no scraping needed) for reliable metadata extraction.
API endpoint: http://export.arxiv.org/api/query?id_list=ARXIV_ID
"""

import re
import xml.etree.ElementTree as ET
import httpx
from paper_mcp.fetchers.base import BaseFetcher, PaperMeta

ARXIV_ID_RE = re.compile(
    r'arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?)',
    re.IGNORECASE
)

ARXIV_API = "http://export.arxiv.org/api/query"
NS = {
    "atom":    "http://www.w3.org/2005/Atom",
    "arxiv":   "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


def _extract_arxiv_id(url: str) -> str | None:
    """Extract the arxiv ID from a URL."""
    match = ARXIV_ID_RE.search(url)
    if match:
        # strip version suffix for API query
        return match.group(1).split('v')[0]
    return None


def _normalise_url(url: str) -> str:
    """Ensure URL has https:// prefix."""
    if not url.startswith('http'):
        return 'https://' + url
    return url


class ArxivFetcher(BaseFetcher):
    """
    Fetches paper metadata from arxiv using the official API.
    No HTML scraping — clean XML response.
    """

    def can_handle(self, url: str) -> bool:
        return 'arxiv.org' in url.lower()

    async def fetch(self, url: str) -> PaperMeta:
        url = _normalise_url(url)
        arxiv_id = _extract_arxiv_id(url)

        if not arxiv_id:
            raise ValueError(f"Could not extract arxiv ID from: {url}")

        # call arxiv API
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                ARXIV_API,
                params={"id_list": arxiv_id, "max_results": 1},
            )
            response.raise_for_status()

        # parse XML
        root    = ET.fromstring(response.text)
        entries = root.findall("atom:entry", NS)

        if not entries:
            raise ValueError(f"No results from arxiv API for ID: {arxiv_id}")

        entry = entries[0]

        # extract fields
        title    = (entry.findtext("atom:title", "", NS) or "").strip().replace('\n', ' ')
        abstract = (entry.findtext("atom:summary", "", NS) or "").strip().replace('\n', ' ')
        year     = (entry.findtext("atom:published", "", NS) or "")[:4]

        authors = [
            a.findtext("atom:name", "", NS).strip()
            for a in entry.findall("atom:author", NS)
        ]

        # find PDF link
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        for link in entry.findall("atom:link", NS):
            if link.get("type") == "application/pdf":
                pdf_url = link.get("href", pdf_url)
                break

        return PaperMeta(
            title    = title,
            authors  = authors,
            abstract = abstract,
            pdf_url  = pdf_url,
            source   = "arxiv",
            url      = url,
            year     = year,
            extra    = {"arxiv_id": arxiv_id},
        )