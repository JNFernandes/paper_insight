"""
Replication agent — produces a step-by-step replication guide with starter Python code.

Two modes (automatically selected):
    Mode 1 — code-based: finds GitHub URL in paper, fetches repo README
    Mode 2 — paper-based: generates starter Python code from methodology

Only runs for research papers (skipped for surveys).
"""

import re
import time
from dotenv import load_dotenv
import anthropic
from tracing.logger import make_trace
from agents.helpers import format_chunks
from agents.fix_code import fix_code_blocks
from tools.store_singleton import get_store

load_dotenv()
client = anthropic.AsyncAnthropic()

GITHUB_RE = re.compile(
    r'https?://github\.com/[\w\-\.]+/[\w\-\.]+',
    re.IGNORECASE
)

SYSTEM_PROMPT_CODE = """You are an expert at writing hands-on replication guides for research papers.

Given the official GitHub repository README and paper methodology excerpts, produce a
practical replication guide using the ACTUAL code and commands from the repository.

Critical rules:
- Use the actual class names, function names, commands, and config values from the README
- Extract real install commands from the repo (requirements.txt, setup.py, conda env, etc.)
- Show actual commands or code from the repository — not paraphrased versions
- Never use placeholder names — use the real names from the repo
- Adapt to whatever field and language the repo uses (Python, MATLAB, R, Julia, etc.)
- If the README is unclear, use the paper excerpts to fill the gap
- CRITICAL: Every statement must be on its own line. Never put two statements on the same line.

Your response must have these sections:

## Replication guide
Source: official repository

### Installation
The exact setup commands from the repository.

### Data / inputs
How to obtain and prepare the inputs, data, or datasets as described in the repo.

### Core usage
The key commands or code to run the paper's main method or experiment.
Taken directly from the repository.

### Reproducing results
How to reproduce the paper's specific reported results.
Include exact commands and expected output values from the paper.

### Expected results
The exact numbers from the paper to verify successful replication.

### Known issues
Common problems when using this specific repository and how to solve them."""


SYSTEM_PROMPT_PAPER = """You are an expert at writing hands-on replication guides for research papers.

Given excerpts from a research paper, produce a replication guide with REAL WORKING CODE
that implements what the paper describes. The paper may be from any field — machine learning,
civil engineering, computational physics, biology, finance, or anything else. Adapt accordingly.

Critical rules:
- Read the paper excerpts carefully to understand what field and methodology is being used
- Choose the appropriate language and libraries for the field (Python with numpy/scipy for
  numerical methods, PyTorch/JAX for ML, sympy for symbolic math, etc.)
- Use the ACTUAL names, values, and equations from the paper — never use placeholders
- Write real runnable code, not pseudocode or descriptions
- Extract exact values (parameters, constants, thresholds, dimensions) from the excerpts
- Mark any value not found in the excerpts with: # inferred — not specified in paper
- CRITICAL: Every statement must be on its own line. Never put two statements on the same line.

Structure your response with these sections, adapting the content to the paper's field:

## Replication guide
Source: paper description (no official code found)

### Installation
Bash code block with the packages needed to run the implementation.
Choose packages appropriate to the field (e.g. numpy/scipy for numerical methods,
torch for ML, fenics for FEM, pandas for data analysis, etc.)

### Core implementation
Python code block implementing the central method, algorithm, model, or simulation
described in the paper. Use the real names from the paper. Include all parameters
with exact values. For ML papers this is the model class. For numerical methods
this is the algorithm. For simulations this is the simulation loop.

### Experiment / validation
Python code block reproducing the paper's key experiment, benchmark, or validation.
Use the exact dataset, parameters, or test cases the paper describes.
Target the exact metric value the paper reports.

### Results verification
Show how to check that your implementation matches the paper's reported results.
Include the exact numbers from the paper as expected values.

### Implementation notes
- Values from paper: list exact numbers/equations taken directly from the paper
- Inferred values: list anything you had to estimate or assume"""


def _find_github_urls(text: str) -> list[str]:
    urls = GITHUB_RE.findall(text)
    seen, clean = set(), []
    for url in urls:
        url = url.rstrip('.,)')
        if url not in seen:
            seen.add(url)
            clean.append(url)
    return clean


async def _fetch_repo_content(github_url: str) -> str:
    import requests
    repo_path = github_url.replace('https://github.com/', '')
    for branch in ['main', 'master']:
        readme_url = f"https://raw.githubusercontent.com/{repo_path}/{branch}/README.md"
        try:
            response = requests.get(readme_url, timeout=15)
            if response.status_code == 200:
                return response.text[:4000]
        except Exception:
            pass
    return ""


def _extract_dependencies(guide: str) -> list[str]:
    deps = []
    patterns = [
        r'pip install ([\w\-\[\],\s>=<\.]+)',
        r'`(torch|tensorflow|jax|transformers|datasets|numpy|pandas)[\w>=<\.]*`',
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, guide, re.IGNORECASE):
            dep = match.group(1).strip()
            if dep and dep not in deps:
                deps.append(dep)
    return deps[:10]


async def replication_agent(state: dict) -> dict:
    """
    Produces a replication guide with starter Python code.
    Skipped entirely for survey papers.

    Reads:  state["paper_id"], state["paper_text"], state["paper_type"]
    Writes: state["replication_guide"], state["replication_source"],
            state["github_url"], state["dependencies"]
    """
    start = time.time()

    # skip for survey papers
    if state.get("paper_type") == "survey":
        trace = make_trace("replication_agent", "ok", start,
                           metadata={"skipped": "survey paper"})
        print("  Replication agent: skipped (survey paper)")
        return {
            **state,
            "replication_guide":  None,
            "replication_source": "skipped — survey paper",
            "github_url":         None,
            "dependencies":       [],
            "traces": state["traces"] + [trace],
        }

    store    = get_store()
    paper_id = state["paper_id"]

    try:
        # step 1 — look for GitHub URLs in paper text
        github_urls  = _find_github_urls(state.get("paper_text", ""))
        github_url   = github_urls[0] if github_urls else None
        repo_content = ""

        if github_url:
            print(f"  Replication agent: found GitHub → {github_url}")
            repo_content = await _fetch_repo_content(github_url)
            if repo_content:
                print(f"  Replication agent: fetched README ({len(repo_content)} chars)")

        # step 2 — retrieve methodology chunks for code generation
        chunks = store.query_multiple(
            paper_id,
            queries = [
                "model architecture layers dimensions hidden size heads",
                "training hyperparameters learning rate batch size optimizer epochs",
                "dataset preprocessing tokenization vocabulary",
                "implementation details code framework library",
                "evaluation metric BLEU accuracy loss benchmark",
            ],
            n_each = 4,
        )
        chunks        = [c for c in chunks if "reference" not in c["section"].lower()][:10]
        paper_context = format_chunks(chunks)

        # step 3 — generate guide with code
        if github_url and repo_content:
            system = SYSTEM_PROMPT_CODE
            prompt = (
                f"Paper title: {state.get('paper_title', 'Unknown')}\n"
                f"GitHub: {github_url}\n\n"
                f"README:\n{repo_content}\n\n"
                f"Paper methodology excerpts:\n{paper_context}"
            )
            source = "official_repo"
        else:
            system = SYSTEM_PROMPT_PAPER
            prompt = (
                f"Paper title: {state.get('paper_title', 'Unknown')}\n\n"
                f"Paper methodology excerpts:\n{paper_context}"
            )
            source = "paper_description"
            if github_url and not repo_content:
                prompt += f"\n\nNote: GitHub URL {github_url} found but README unavailable."

        response = await client.messages.create(
            model      = "claude-sonnet-4-6",
            max_tokens = 3500,
            system     = system,
            messages   = [
                {"role": "user", "content": prompt},
            ],
        )
        guide  = fix_code_blocks(response.content[0].text)
        tokens = response.usage.input_tokens + response.usage.output_tokens
        deps   = _extract_dependencies(guide)

        trace = make_trace(
            "replication_agent", "ok", start,
            tokens   = tokens,
            metadata = {
                "source":     source,
                "github_url": github_url,
                "has_readme": bool(repo_content),
                "guide_len":  len(guide),
            }
        )
        print(f"  Replication agent: {source} ({tokens} tokens, {len(guide)} chars)")

        return {
            **state,
            "replication_guide":  guide,
            "replication_source": source,
            "github_url":         github_url,
            "dependencies":       deps,
            "traces": state["traces"] + [trace],
        }

    except Exception as e:
        trace = make_trace("replication_agent", "error", start, error=str(e))
        print(f"  Replication agent failed: {e}")
        return {
            **state,
            "replication_guide":  None,
            "replication_source": "failed",
            "github_url":         None,
            "dependencies":       [],
            "traces": state["traces"] + [trace],
        }