#!/usr/bin/env python
"""CLI entry point for prompt-eval."""

import argparse
import logging

from evaluator.models import PROVIDER_MODELS
from evaluator.runner import run

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def parse_args():
    parser = argparse.ArgumentParser(description="Run prompt evaluations.")
    parser.add_argument(
        "--task",
        required=True,
        choices=["classification", "summarization", "json_extraction"],
    )
    parser.add_argument(
        "--providers",
        default=",".join(PROVIDER_MODELS.keys()),
        help="Comma-separated provider names, e.g. anthropic,groq (default: all)",
    )
    parser.add_argument(
        "--judge",
        default="groq:llama-3.3-70b-versatile",
        help='Any "provider:model" string accepted by init_chat_model.',
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Skip metrics and judge, print raw outputs only.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    run(task=args.task, providers=providers, judge_spec=args.judge, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
