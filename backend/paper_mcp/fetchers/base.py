"""
Base fetcher interface for Paper Insight MCP server.

Each fetcher handles a specific academic source:
    ArxivFetcher    → arxiv.org
    AclFetcher      → aclanthology.org
    GenericFetcher  → any other academic URL

All fetchers return a PaperMeta dataclass.
"""

from dataclasses import dataclass, field
from abc import ABC, abstractmethod


@dataclass
class PaperMeta:
    """Metadata extracted from an academic paper page."""
    title:    str
    authors:  list[str]
    abstract: str
    pdf_url:  str
    source:   str           # "arxiv" | "acl" | "neurips" | "generic"
    url:      str           # original URL
    year:     str = ""
    venue:    str = ""
    extra:    dict = field(default_factory=dict)


class BaseFetcher(ABC):
    """
    Abstract base class for all paper fetchers.

    Subclasses implement:
        can_handle(url) → bool       does this fetcher handle this URL?
        fetch(url)      → PaperMeta  extract metadata + PDF URL
    """

    @abstractmethod
    def can_handle(self, url: str) -> bool:
        """Return True if this fetcher can handle the given URL."""
        ...

    @abstractmethod
    async def fetch(self, url: str) -> PaperMeta:
        """
        Fetch paper metadata from the given URL.

        Args:
            url: the academic paper page URL

        Returns:
            PaperMeta with title, authors, abstract, pdf_url

        Raises:
            ValueError if metadata cannot be extracted
        """
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__