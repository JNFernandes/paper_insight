"""
Classifier agent — detects whether a paper is a research paper or a survey.

This runs BEFORE the specialist agents so the pipeline can:
    - skip the replication agent for survey papers
    - adapt the synthesis prompt to the paper type

Detection strategy:
    1. Read the abstract and introduction (first ~3000 chars)
    2. Ask Claude to classify with confidence score
    3. Return "research" or "survey"

Research paper:
    - proposes a new method, model, or system
    - has experiments with results and metrics
    - compares against baselines
    - has a methodology section

Survey / state of the art paper:
    - reviews and categorises existing work
    - no novel experiments
    - broad literature coverage
    - structured around research themes or timelines
"""

import json
import re
import time
from dotenv import load_dotenv
import anthropic
from tracing.logger import make_trace

load_dotenv()
client = anthropic.AsyncAnthropic()

SYSTEM_PROMPT = """You are an expert at classifying academic papers.

Classify the paper as either:
- "research": proposes a novel method, model, architecture, or system with experiments
- "survey": reviews and summarises existing work without novel experiments

Read the abstract and introduction carefully.

Key signals for "research":
  - "we propose", "we present", "we introduce", "our method", "our model"
  - specific experimental results and metrics
  - comparison against baselines
  - dataset descriptions for training/evaluation

Key signals for "survey":
  - "we survey", "we review", "we categorise", "overview of"
  - broad literature coverage
  - no novel experiments
  - taxonomy or classification of existing methods

Respond with ONLY a JSON object:
{
  "paper_type": "research" or "survey",
  "confidence": 0.0 to 1.0,
  "reasoning": "one sentence explanation"
}"""


def _parse_response(text: str) -> dict:
    text = re.sub(r'```json\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'```\s*', '', text).strip()
    try:
        data = json.loads(text)
        return {
            "paper_type": data.get("paper_type", "research"),
            "confidence":  float(data.get("confidence", 0.8)),
            "reasoning":   data.get("reasoning", ""),
        }
    except (json.JSONDecodeError, ValueError):
        return {"paper_type": "research", "confidence": 0.5, "reasoning": "Could not parse"}


async def classifier_agent(state: dict) -> dict:
    """
    Classifies the paper as research or survey.

    Reads:  state["paper_text"]
    Writes: state["paper_type"], state["paper_type_confidence"],
            state["paper_type_reasoning"]
    """
    start = time.time()

    # use only the first 3000 chars — abstract + intro is enough
    text_preview = state.get("paper_text", "")[:3000]

    try:
        response = await client.messages.create(
            model      = "claude-haiku-4-5-20251001",   # fast + cheap for classification
            max_tokens = 256,
            system     = SYSTEM_PROMPT,
            messages   = [{"role": "user", "content": f"Classify this paper:\n\n{text_preview}"}],
        )
        result = _parse_response(response.content[0].text)
        tokens = response.usage.input_tokens + response.usage.output_tokens

        trace = make_trace(
            "classifier", "ok", start,
            tokens   = tokens,
            metadata = {
                "paper_type": result["paper_type"],
                "confidence": result["confidence"],
            }
        )
        print(f"  Classifier → {result['paper_type']} ({result['confidence']:.0%} confidence)")
        print(f"  Reason: {result['reasoning']}")

    except Exception as e:
        result = {"paper_type": "research", "confidence": 0.5, "reasoning": str(e)}
        trace  = make_trace("classifier", "error", start, error=str(e))
        print(f"  Classifier failed: {e} — defaulting to research")

    return {
        **state,
        "paper_type":            result["paper_type"],
        "paper_type_confidence": result["confidence"],
        "paper_type_reasoning":  result["reasoning"],
        "traces": state["traces"] + [trace],
    }