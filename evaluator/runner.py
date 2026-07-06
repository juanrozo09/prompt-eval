"""Loads prompts + datasets, invokes models, and orchestrates metrics/judge scoring."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.table import Table

from evaluator import metrics
from evaluator.judge import run_judge
from evaluator.models import get_model

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = ROOT / "prompts"
DATASET_DIR = ROOT / "dataset"
RESULTS_DIR = ROOT / "results"

console = Console()


def load_prompts(task: str) -> dict:
    task_dir = PROMPTS_DIR / task
    files = sorted(task_dir.glob("*.txt"))
    if not files:
        raise SystemExit(f"No prompt variants found in {task_dir}")
    return {f.stem: f.read_text() for f in files}


def load_dataset(task: str) -> list:
    path = DATASET_DIR / f"{task}.json"
    if not path.exists():
        raise SystemExit(f"No dataset found at {path}")
    return json.loads(path.read_text())


def load_schema() -> dict:
    path = DATASET_DIR / "json_extraction_schema.json"
    return json.loads(path.read_text())


def generate_raw_results(task: str, prompts: dict, dataset: list, providers: list) -> list:
    active_models = {}
    for provider in providers:
        model = get_model(provider)
        if model is not None:
            active_models[provider] = model

    if not active_models:
        raise SystemExit(
            "No providers available (missing API keys or unreachable). "
            "Check your .env file against .env.example."
        )

    results = []
    for variant, template in prompts.items():
        for provider, model in active_models.items():
            for item in dataset:
                prompt_text = template.format(input=item["input"])
                start = time.monotonic()
                error = None
                try:
                    response = model.invoke(prompt_text)
                    text = getattr(response, "text", None)
                    raw_output = str(text) if text is not None else str(response)
                except Exception as exc:
                    raw_output = ""
                    error = str(exc)
                    logger.warning(
                        "Invocation failed [%s/%s/%s]: %s", variant, provider, item["id"], exc
                    )
                latency_s = time.monotonic() - start

                record = {
                    "variant": variant,
                    "provider": provider,
                    "id": item["id"],
                    "input": item["input"],
                    "expected": item.get("expected"),
                    "raw_output": raw_output,
                    "latency_s": latency_s,
                    "error": error,
                }

                if task == "json_extraction":
                    try:
                        record["parsed_json"] = json.loads(raw_output)
                        record["parse_error"] = None
                    except (json.JSONDecodeError, TypeError) as exc:
                        record["parsed_json"] = None
                        record["parse_error"] = str(exc)

                results.append(record)
    return results


def _group_by_variant_provider(results: list) -> dict:
    groups = defaultdict(list)
    for r in results:
        groups[(r["variant"], r["provider"])].append(r)
    return groups


def score_deterministic(task: str, groups: dict, schema: dict) -> dict:
    scored = {}
    for key, items in groups.items():
        if task == "classification":
            scored[key] = metrics.score_classification(items)
        elif task == "json_extraction":
            scored[key] = metrics.score_json_extraction(items, schema)
        else:
            scored[key] = metrics.score_summarization(items)
    return scored


def _judge_average(task: str, judged_items: list) -> float | None:
    scores = []
    for item in judged_items:
        judge = item.get("judge")
        if not judge:
            continue
        if task == "classification":
            scores.append(judge["label_quality"] / 5)
        elif task == "json_extraction":
            scores.append(judge["semantic_correctness"] / 5)
        else:
            scores.append((judge["faithfulness"] / 5 + judge["conciseness"] / 5) / 2)
    return sum(scores) / len(scores) if scores else None


def _deterministic_average(task: str, det: dict) -> float | None:
    if task == "classification":
        return det["f1"]
    if task == "json_extraction":
        return (det["parse_success_rate"] + det["schema_compliance_rate"]) / 2
    values = [v for v in (det["rouge_l"], det["bert_score_f1"]) if v is not None]
    return sum(values) / len(values) if values else None


def _composite(det_avg: float | None, judge_avg: float | None) -> float | None:
    if det_avg is not None and judge_avg is not None:
        return 0.5 * det_avg + 0.5 * judge_avg
    if det_avg is not None:
        return det_avg
    if judge_avg is not None:
        return judge_avg
    return None


async def run_judges(task: str, judge_spec: str, scored: dict) -> dict:
    flat_candidates = []
    for key, det in scored.items():
        for cand in det["judge_candidates"]:
            flat_candidates.append({**cand, "_group": key})

    judged_flat = await run_judge(task, judge_spec, flat_candidates)

    judged_by_group = defaultdict(list)
    for item in judged_flat:
        judged_by_group[item["_group"]].append(item)
    return judged_by_group


def attach_judge_scores(raw_results: list, judged_by_group: dict) -> None:
    """Merge each item's judge score/reasoning back onto its raw_results record in place."""
    judge_lookup = {
        (variant, provider, item["id"]): item.get("judge")
        for (variant, provider), items in judged_by_group.items()
        for item in items
    }
    for r in raw_results:
        r["judge"] = judge_lookup.get((r["variant"], r["provider"], r["id"]))


def build_leaderboard(task: str, scored: dict, judged_by_group: dict) -> list:
    rows = []
    for key, det in scored.items():
        variant, provider = key
        judged_items = judged_by_group.get(key, [])
        judge_avg = _judge_average(task, judged_items)
        det_avg = _deterministic_average(task, det)
        composite = _composite(det_avg, judge_avg)
        rows.append(
            {
                "variant": variant,
                "provider": provider,
                "deterministic": det,
                "judge_avg": judge_avg,
                "composite": composite,
            }
        )
    rows.sort(key=lambda r: (r["composite"] is None, -(r["composite"] or 0)))
    return rows


def print_leaderboard(task: str, rows: list):
    table = Table(title=f"Leaderboard: {task}")
    table.add_column("Variant")
    table.add_column("Provider")

    if task == "classification":
        for col in ("Accuracy", "Precision", "Recall", "F1", "Judge (label_quality)"):
            table.add_column(col)
    elif task == "json_extraction":
        for col in ("Parse Rate", "Schema Rate", "Judge (semantic)"):
            table.add_column(col)
    else:
        for col in ("ROUGE-L", "BERTScore F1", "Judge (faithful/concise)"):
            table.add_column(col)

    table.add_column("Composite", style="bold")

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else "-"

    for row in rows:
        det = row["deterministic"]
        if task == "classification":
            metric_cells = [fmt(det["accuracy"]), fmt(det["precision"]), fmt(det["recall"]), fmt(det["f1"]), fmt(row["judge_avg"])]
        elif task == "json_extraction":
            metric_cells = [fmt(det["parse_success_rate"]), fmt(det["schema_compliance_rate"]), fmt(row["judge_avg"])]
        else:
            metric_cells = [fmt(det["rouge_l"]), fmt(det["bert_score_f1"]), fmt(row["judge_avg"])]

        table.add_row(row["variant"], row["provider"], *metric_cells, fmt(row["composite"]))

    console.print(table)


def print_dry_run(task: str, results: list):
    table = Table(title=f"Dry run: {task}")
    table.add_column("Variant")
    table.add_column("Provider")
    table.add_column("ID")
    table.add_column("Latency (s)")
    table.add_column("Raw Output")

    for r in results:
        output = (r["raw_output"] or r["error"] or "")[:200]
        table.add_row(r["variant"], r["provider"], r["id"], f"{r['latency_s']:.2f}", output)

    console.print(table)


def save_results(task: str, rows: list, raw_results: list):
    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"run_{task}_{timestamp}.json"

    payload = {
        "task": task,
        "timestamp": timestamp,
        "raw_results": raw_results,
        "leaderboard": rows,
    }
    path.write_text(json.dumps(payload, indent=2, default=str))
    console.print(f"[dim]Saved results to {path}[/dim]")


def run(task: str, providers: list, judge_spec: str, dry_run: bool):
    prompts = load_prompts(task)
    dataset = load_dataset(task)
    schema = load_schema() if task == "json_extraction" else None

    raw_results = generate_raw_results(task, prompts, dataset, providers)

    if dry_run:
        print_dry_run(task, raw_results)
        return

    scoreable_results = [r for r in raw_results if r["error"] is None]
    failed_count = len(raw_results) - len(scoreable_results)
    if failed_count:
        logger.warning(
            "%d item(s) failed model invocation and are excluded from scoring/judging.",
            failed_count,
        )

    groups = _group_by_variant_provider(scoreable_results)
    scored = score_deterministic(task, groups, schema)
    judged_by_group = asyncio.run(run_judges(task, judge_spec, scored))
    attach_judge_scores(raw_results, judged_by_group)

    rows = build_leaderboard(task, scored, judged_by_group)
    print_leaderboard(task, rows)
    save_results(task, rows, raw_results)
