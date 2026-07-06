"""Deterministic (non-LLM) scorers, run before any judge call."""

import json
import logging

from jsonschema import ValidationError, validate
from rouge_score import rouge_scorer
from sklearn.metrics import precision_recall_fscore_support

logger = logging.getLogger(__name__)

_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
_bert_scorer = None


def _get_bert_scorer():
    global _bert_scorer
    if _bert_scorer is None:
        from bert_score import BERTScorer

        _bert_scorer = BERTScorer(lang="en")
    return _bert_scorer


def score_classification(results):
    """results: list of {id, input, expected, raw_output}."""
    labeled = [r for r in results if r["expected"] is not None]
    unlabeled = [r for r in results if r["expected"] is None]

    metrics = {"accuracy": None, "precision": None, "recall": None, "f1": None}
    if labeled:
        y_true = [r["expected"].strip().lower() for r in labeled]
        y_pred = [r["raw_output"].strip().lower() for r in labeled]
        accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )
        metrics.update(accuracy=accuracy, precision=precision, recall=recall, f1=f1)

    return {**metrics, "judge_candidates": unlabeled}


def score_json_extraction(results, schema):
    """results: list of {id, input, expected, raw_output}."""
    judge_candidates = []
    parse_successes = 0
    schema_compliant = 0

    for r in results:
        parsed = None
        try:
            parsed = json.loads(r["raw_output"])
            parse_successes += 1
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("Item %s: failed to parse JSON (%s)", r.get("id"), exc)
            continue

        try:
            validate(instance=parsed, schema=schema)
        except ValidationError as exc:
            logger.warning("Item %s: failed schema validation (%s)", r.get("id"), exc.message)
            continue

        schema_compliant += 1
        judge_candidates.append({**r, "parsed": parsed})

    total = len(results) or 1
    return {
        "parse_success_rate": parse_successes / total,
        "schema_compliance_rate": schema_compliant / total,
        "judge_candidates": judge_candidates,
    }


def score_summarization(results):
    """results: list of {id, input, expected, raw_output}."""
    scored = [r for r in results if r["expected"] is not None]

    rouge_l = None
    bert_f1 = None
    if scored:
        rouge_scores = [
            _rouge.score(r["expected"], r["raw_output"])["rougeL"].fmeasure for r in scored
        ]
        rouge_l = sum(rouge_scores) / len(rouge_scores)

        cands = [r["raw_output"] for r in scored]
        refs = [r["expected"] for r in scored]
        _, _, f1 = _get_bert_scorer().score(cands, refs)
        bert_f1 = f1.mean().item()

    return {
        "rouge_l": rouge_l,
        "bert_score_f1": bert_f1,
        "judge_candidates": results,
    }
