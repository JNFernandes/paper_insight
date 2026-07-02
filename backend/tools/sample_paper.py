"""
Downloads a sample arxiv paper for testing Paper Insight.

Uses "Attention Is All You Need" (Vaswani et al. 2017) as the default
test paper — well-known, freely available, good variety of sections.

Run:
    python tools/sample_paper.py
    python tools/sample_paper.py --url https://arxiv.org/abs/2005.14165
"""

import argparse
import sys
from pathlib import Path

# add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.ingestion import extract_from_url

DEFAULT_PAPERS = {
    "attention":     "https://arxiv.org/abs/1706.03762",  # Attention Is All You Need
    "bert":          "https://arxiv.org/abs/1810.04805",  # BERT
    "gpt3":          "https://arxiv.org/abs/2005.14165",  # GPT-3
    "rag":           "https://arxiv.org/abs/2005.11401",  # RAG paper
    "chain_thought": "https://arxiv.org/abs/2201.11903",  # Chain of Thought
}


def download_sample(name_or_url: str = "attention", save_dir: str = "data") -> None:
    """Download and verify a sample paper."""

    # resolve name to URL
    if name_or_url in DEFAULT_PAPERS:
        url  = DEFAULT_PAPERS[name_or_url]
        name = name_or_url
    else:
        url  = name_or_url
        name = "custom"

    print(f"\nPaper Insight — downloading sample paper")
    print(f"  Name: {name}")
    print(f"  URL:  {url}")
    print(f"  Dir:  {save_dir}/")
    print()

    try:
        paper = extract_from_url(url, save_dir=save_dir)

        print(f"  Title:  {paper.title}")
        print(f"  Pages:  {paper.metadata['page_count']}")
        print(f"  Chars:  {paper.metadata['char_count']:,}")
        print(f"  ID:     {paper.paper_id}")
        print()

        # show a preview
        preview = paper.full_text[:300].replace('\n', ' ')
        print(f"  Preview: {preview}...")
        print()
        print("Download complete. Paper ready for indexing.")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download a sample paper for Paper Insight")
    parser.add_argument(
        "--paper", "-p",
        default = "attention",
        help    = f"Paper name or arxiv URL. Names: {list(DEFAULT_PAPERS.keys())}",
    )
    parser.add_argument(
        "--dir", "-d",
        default = "data",
        help    = "Directory to save the PDF (default: data/)",
    )
    args = parser.parse_args()
    download_sample(args.paper, args.dir)