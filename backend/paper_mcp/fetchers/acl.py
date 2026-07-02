"""
ACL Anthology fetcher — extracts paper metadata from aclanthology.org.

Handles URLs like:
    https://aclanthology.org/2023.acl-long.1
    https://aclanthology.org/P19-1001
    https://aclanthology.org/2020.emnlp-main.1.pdf

ACL Anthology provides a clean JSON API:
    https://aclanthology.org/{paper_id}.json
"""

import re
import httpx
from paper_mcp.fetchers.base import BaseFetcher, PaperMeta

ACL_ID_RE = re.compile(
    r'aclanthology\.org/([A-Za-z0-9\-\.]+?)(?:\.pdf)?(?:\s|$|/)',
    re.IGNORECASE
)


def _extract_acl_id(url: str) -> str | None:
    """Extract ACL paper ID from URL."""
    # strip .pdf suffix
    clean = url.rstrip('/').replace('.pdf', '')
    parts = clean.split('aclanthology.org/')
    if len(parts) < 2:
        return None
    paper_id = parts[1].strip('/')
    return paper_id if paper_id else None


class AclFetcher(BaseFetcher):
    """
    Fetches paper metadata from ACL Anthology using their JSON API.
    """

    def can_handle(self, url: str) -> bool:
        return 'aclanthology.org' in url.lower()

    async def fetch(self, url: str) -> PaperMeta:
        if not url.startswith('http'):
            url = 'https://' + url

        paper_id = _extract_acl_id(url)
        if not paper_id:
            raise ValueError(f"Could not extract ACL paper ID from: {url}")

        # try JSON API first
        json_url = f"https://aclanthology.org/{paper_id}.json"

        async with httpx.AsyncClient(timeout=30) as client:
            try:
                resp = await client.get(json_url)
                resp.raise_for_status()
                data = resp.json()

                title    = data.get("title", "")
                abstract = data.get("abstract", "")
                year     = str(data.get("year", ""))
                venue    = data.get("venue", "")
                pdf_url  = data.get("pdf", f"https://aclanthology.org/{paper_id}.pdf")

                authors = []
                for a in data.get("author", []):
                    name = f"{a.get('given', '')} {a.get('family', '')}".strip()
                    if name:
                        authors.append(name)

                return PaperMeta(
                    title    = title,
                    authors  = authors,
                    abstract = abstract,
                    pdf_url  = pdf_url,
                    source   = "acl",
                    url      = url,
                    year     = year,
                    venue    = venue,
                    extra    = {"paper_id": paper_id},
                )

            except (httpx.HTTPError, ValueError):
                # fallback — construct PDF URL directly
                pdf_url = f"https://aclanthology.org/{paper_id}.pdf"
                return PaperMeta(
                    title    = paper_id,
                    authors  = [],
                    abstract = "",
                    pdf_url  = pdf_url,
                    source   = "acl",
                    url      = url,
                    extra    = {"paper_id": paper_id},
                )