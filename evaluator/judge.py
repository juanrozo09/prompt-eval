"""LLM-as-judge scoring, invoked only where deterministic metrics can't reach."""

import asyncio
import logging
import os

from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field

from evaluator.models import LANGCHAIN_PROVIDER_KEYS

logger = logging.getLogger(__name__)


class ClassificationJudgeResult(BaseModel):
    label_quality: int = Field(ge=1, le=5, description="Quality of the assigned label, 1-5")
    reasoning: str


class JsonExtractionJudgeResult(BaseModel):
    semantic_correctness: int = Field(
        ge=1, le=5, description="How correctly the extracted fields reflect the source text, 1-5"
    )
    reasoning: str


class SummarizationJudgeResult(BaseModel):
    faithfulness: int = Field(
        ge=1, le=5, description="1-5, no claims absent from the input"
    )
    conciseness: int = Field(ge=1, le=5, description="1-5, tightness of the summary")
    reasoning: str


_JUDGE_SCHEMAS = {
    "classification": ClassificationJudgeResult,
    "json_extraction": JsonExtractionJudgeResult,
    "summarization": SummarizationJudgeResult,
}

_CLASSIFICATION_PROMPT = """You are evaluating the quality of a sentiment label assigned to a \
piece of text for which no ground-truth label exists.

Text: {input}
Assigned label: {raw_output}

Rate label_quality from 1 (poor - label is clearly wrong or nonsensical) to 5 (excellent - \
label is well justified given the text)."""

_JSON_EXTRACTION_PROMPT = """You are evaluating whether extracted JSON data correctly reflects \
the information in a source text.

Source text: {input}
Extracted JSON: {raw_output}

Rate semantic_correctness from 1 (fields are wrong or fabricated) to 5 (all fields correctly \
match the source text)."""

_SUMMARIZATION_PROMPT = """You are evaluating a summary of a source text.

Source text: {input}
Summary: {raw_output}

Rate faithfulness from 1 (contains claims not supported by the source text) to 5 (every claim \
is fully supported by the source text). Separately rate conciseness from 1 (verbose or \
redundant) to 5 (tight, no unnecessary words)."""

_PROMPTS = {
    "classification": _CLASSIFICATION_PROMPT,
    "json_extraction": _JSON_EXTRACTION_PROMPT,
    "summarization": _SUMMARIZATION_PROMPT,
}


def get_judge_model(judge_spec: str):
    """Return an initialised judge model, or None if its provider's API key is missing."""
    provider_prefix = judge_spec.split(":", 1)[0]
    required_key = LANGCHAIN_PROVIDER_KEYS.get(provider_prefix)
    if required_key and not os.environ.get(required_key):
        logger.warning(
            "Skipping judge '%s': missing %s in environment.", judge_spec, required_key
        )
        return None

    try:
        return init_chat_model(judge_spec, temperature=0)
    except Exception as exc:
        logger.warning("Failed to initialise judge '%s': %s", judge_spec, exc)
        return None


async def _judge_one(structured_model, task, item):
    prompt = _PROMPTS[task].format(input=item["input"], raw_output=item["raw_output"])
    try:
        result = await structured_model.ainvoke(prompt)
        return {**item, "judge": result.model_dump()}
    except Exception as exc:
        logger.warning("Judge call failed for item %s: %s", item.get("id"), exc)
        return {**item, "judge": None}


async def run_judge(task: str, judge_spec: str, candidates: list):
    """Score `candidates` concurrently for `task`. Returns candidates merged with judge results."""
    if not candidates:
        return []

    model = get_judge_model(judge_spec)
    if model is None:
        return [{**item, "judge": None} for item in candidates]

    structured_model = model.with_structured_output(_JUDGE_SCHEMAS[task])
    tasks = [_judge_one(structured_model, task, item) for item in candidates]
    return await asyncio.gather(*tasks)
