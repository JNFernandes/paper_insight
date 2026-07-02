"""
Generic fetcher — extracts paper metadata from any academic URL
using BeautifulSoup HTML parsing.

Handles:
    - NeurIPS papers
    - ICML papers
    - ICLR (OpenReview)
    - Semantic Scholar
    - Any page with standard meta tags (og:title, citation_title, etc.)

Strategy:
    1. Fetch the HTML page
    2. Try structured meta tags first (citation_*, og:*, schema.org)
    3. Fall back to heuristic parsing (largest heading, first paragraph)
    4. Find PDF link by looking for .pdf links or "PDF" anchor text
"""

import re
import httpx
from paper_mcp.fetchers.base import BaseFetcher, PaperMeta

PDF_LINK_RE = re.compile(r'href=["\']([^"\']+\.pdf[^"\']*)["\']', re.IGNORECASE)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; PaperInsight/1.0; "
        "+https://github.com/paper-insight)"
    )
}


def _find_pdf_url(html: str, base_url: str) -> str:
    """Find PDF URL in HTML — tries multiple strategies."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, 'html.parser')

    # strategy 1 — meta citation_pdf_url (Google Scholar standard)
    meta = soup.find('meta', attrs={'name': 'citation_pdf_url'})
    if meta and meta.get('content'):
        return meta['content']

    # strategy 2 — link with rel="alternate" and type="application/pdf"
    link = soup.find('link', attrs={'type': 'application/pdf'})
    if link and link.get('href'):
        href = link['href']
        return _make_absolute(href, base_url)

    # strategy 3 — anchor with text containing "PDF" or href ending in .pdf
    for a in soup.find_all('a', href=True):
        href  = a['href']
        text  = a.get_text().strip().lower()
        if href.endswith('.pdf') or 'pdf' in text[:10]:
            return _make_absolute(href, base_url)

    # strategy 4 — regex scan
    matches = PDF_LINK_RE.findall(html)
    if matches:
        return _make_absolute(matches[0], base_url)

    return ""


def _extract_meta(html: str) -> dict:
    """Extract structured metadata from HTML meta tags."""
    from bs4 import BeautifulSoup
    soup    = BeautifulSoup(html, 'html.parser')
    result  = {}

    # citation meta tags (Google Scholar / academic standard)
    for tag in soup.find_all('meta'):
        name    = tag.get('name', '') or tag.get('property', '')
        content = tag.get('content', '')
        if not content:
            continue

        if name == 'citation_title':
            result['title'] = content
        elif name == 'citation_abstract':
            result['abstract'] = content
        elif name == 'citation_author':
            result.setdefault('authors', []).append(content)
        elif name == 'citation_date' or name == 'citation_publication_date':
            result['year'] = content[:4]
        elif name == 'og:title' and 'title' not in result:
            result['title'] = content
        elif name == 'og:description' and 'abstract' not in result:
            result['abstract'] = content
        elif name == 'description' and 'abstract' not in result:
            result['abstract'] = content

    # fallback title from <title> tag
    if 'title' not in result:
        title_tag = soup.find('title')
        if title_tag:
            result['title'] = title_tag.get_text().strip()

    # fallback abstract from first long paragraph
    if 'abstract' not in result:
        for p in soup.find_all('p'):
            text = p.get_text().strip()
            if len(text) > 200:
                result['abstract'] = text[:1000]
                break

    return result


def _make_absolute(url: str, base_url: str) -> str:
    """Convert relative URL to absolute."""
    if url.startswith('http'):
        return url
    from urllib.parse import urljoin
    return urljoin(base_url, url)


class GenericFetcher(BaseFetcher):
    """
    Generic HTML fetcher for any academic URL.
    Falls back to BeautifulSoup parsing when no specific fetcher matches.
    """

    def can_handle(self, url: str) -> bool:
        # handles everything — always the last resort
        return True

    async def fetch(self, url: str) -> PaperMeta:
        if not url.startswith('http'):
            url = 'https://' + url

        async with httpx.AsyncClient(
            timeout  = 30,
            headers  = HEADERS,
            follow_redirects = True,
        ) as client:
            response = await client.get(url)
            response.raise_for_status()
            html = response.text

        meta    = _extract_meta(html)
        pdf_url = _find_pdf_url(html, url)

        # detect source from URL
        source = "generic"
        if "neurips.cc"    in url: source = "neurips"
        elif "openreview"  in url: source = "iclr"
        elif "icml.cc"     in url: source = "icml"
        elif "semanticscholar" in url: source = "semantic_scholar"
        elif "nature.com"  in url: source = "nature"
        elif "springer"    in url: source = "springer"

        return PaperMeta(
            title    = meta.get('title',    url.split('/')[-1]),
            authors  = meta.get('authors',  []),
            abstract = meta.get('abstract', ''),
            pdf_url  = pdf_url,
            source   = source,
            url      = url,
            year     = meta.get('year', ''),
        )