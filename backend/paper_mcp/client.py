"""
Paper Insight MCP Client.

Connects to the Paper Insight MCP server over SSE and calls its tools.
Used by api.py when the user provides a URL instead of uploading a PDF.
"""

import json
import os
from mcp import ClientSession
from mcp.client.sse import sse_client

MCP_SERVER_URL = os.getenv("MCP_SERVER_URL", "http://localhost:8001/sse")


class PaperMCPClient:
    """Thin async client for the Paper Insight MCP server."""

    def __init__(self, server_url: str = MCP_SERVER_URL):
        self.server_url = server_url

    async def fetch_paper(self, url: str) -> dict:
        """Extract metadata and PDF URL from any academic paper page."""
        return await self._call("fetch_paper", {"url": url})

    async def download_pdf(self, url: str, filename: str = "") -> dict:
        """Download a PDF to local disk."""
        args = {"url": url}
        if filename:
            args["filename"] = filename
        return await self._call("download_pdf", args)

    async def search_arxiv(
        self,
        query:       str,
        max_results: int = 5,
        category:    str = "",
    ) -> list[dict]:
        """Search arxiv for papers."""
        result = await self._call("search_arxiv", {
            "query":       query,
            "max_results": max_results,
            "category":    category,
        })
        if isinstance(result, list):
            return result
        return result.get("results", [])

    async def _call(self, tool_name: str, arguments: dict) -> dict:
        """Make a single tool call to the MCP server via SSE."""
        async with sse_client(self.server_url) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                if result.content:
                    text = result.content[0].text
                    try:
                        return json.loads(text)
                    except json.JSONDecodeError:
                        return {"raw": text}
                return {"error": "Empty response from MCP server"}


async def fetch_and_download(url: str) -> tuple[dict, str]:
    """
    Fetch paper metadata and download PDF in one call.
    Returns (meta_dict, local_pdf_path).
    """
    client = PaperMCPClient()

    meta = await client.fetch_paper(url)
    if "error" in meta:
        raise RuntimeError(f"Could not fetch paper: {meta['error']}")

    pdf_url = meta.get("pdf_url", "")
    if not pdf_url:
        raise RuntimeError(f"No PDF URL found for: {url}")

    # use URL-based filename so paper_id matches the downloaded file
    url_stem  = url.split("/")[-1].replace(".pdf", "")
    filename  = "".join(c if c.isalnum() or c in "-_." else "_" for c in url_stem)
    download  = await client.download_pdf(pdf_url, filename=filename)

    if "error" in download:
        raise RuntimeError(f"Could not download PDF: {download['error']}")

    return meta, download["path"]