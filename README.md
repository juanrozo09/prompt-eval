# prompt-eval

A lightweight framework for evaluating and comparing prompt variants across LLM providers, combining deterministic metrics with LLM-as-judge scoring.

## Table of Contents

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Getting Started](#getting-started)
- [Usage](#usage)
  - [CLI Flags](#cli-flags)
  - [Metrics](#metrics)
  - [Composite Score](#composite-score)
  - [Adding Prompts, Datasets, and Providers](#adding-prompts-datasets-and-providers)
- [Examples](#examples)
- [Project Status](#project-status)

## Introduction

`prompt-eval` answers a simple question: **which prompt, on which model, actually performs best for a given task?**

You write one or more prompt *variants* for a task (e.g. a "basic" version and a "few-shot" version), point the runner at a small labeled dataset, and it will:

1. Run every `(prompt variant × dataset item × provider)` combination through the model.
2. Score each response with fast, deterministic metrics (accuracy, ROUGE, schema validation, etc.).
3. Fall back to an LLM judge only for the cases deterministic metrics can't resolve (ambiguous labels, semantic correctness, faithfulness).
4. Print a ranked leaderboard and save the full run (raw outputs, scores, judge reasoning) to `results/`.

Three task types are supported out of the box: **classification**, **summarization**, and **json_extraction**.

## Architecture

```
prompt-eval/
├── run_eval.py                  # CLI entry point (argparse)
├── prompts/
│   ├── classification/          # versioned .txt prompt variants, use {input} as placeholder
│   ├── summarization/
│   └── json_extraction/
├── dataset/
│   ├── classification.json      # [{"id", "input", "expected"}, ...]
│   ├── summarization.json
│   ├── json_extraction.json
│   └── json_extraction_schema.json   # JSON Schema the extraction output must satisfy
├── evaluator/
│   ├── models.py                 # provider -> langchain model initialisation
│   ├── metrics.py                 # deterministic, non-LLM scorers
│   ├── judge.py                   # LLM-as-judge, structured output, async
│   └── runner.py                  # orchestrates generation -> metrics -> judge -> leaderboard
└── results/
    └── run_{task}_{timestamp}.json  # full record of every run
```

**Data flow** for a single `run_eval.py --task <task>` invocation:

```
prompts/{task}/*.txt  ─┐
dataset/{task}.json    ├─▶ generate_raw_results()  ─▶  raw results (variant × provider × item)
providers (CLI flag)  ─┘         │
                                  ▼
                    score_deterministic()  (evaluator/metrics.py)
                                  │
                    ┌─────────────┴─────────────┐
                    ▼                             ▼
        scores where ground truth exists   items flagged as judge_candidates
                    │                             │
                    │                             ▼
                    │                   run_judge()  (evaluator/judge.py, async, concurrent)
                    │                             │
                    └─────────────┬───────────────┘
                                  ▼
                    build_leaderboard() -> composite score
                                  │
                                  ▼
              print_leaderboard() (rich table)  +  save_results() (results/*.json)
```

**Key design decisions:**

- **Deterministic metrics run first, always.** The judge is only invoked where numbers genuinely can't reach — an unlabeled classification item, a schema-valid-but-semantically-uncertain extraction, or summarization faithfulness (which no n-gram/embedding metric can detect). This keeps evaluation cheap and reproducible; the judge is the expensive, non-deterministic layer used sparingly.
- **`init_chat_model` as the single model interface.** Every provider (Anthropic, OpenAI, Groq, Gemini, Ollama) is initialised the same way in `evaluator/models.py`, so adding a provider is a one-line dict entry, not new integration code. The judge uses the exact same interface, so any `"provider:model"` string works as a judge, including ones not in `PROVIDER_MODELS`.
- **Missing keys degrade gracefully.** `get_model()` returns `None` and logs a warning if a provider's API key isn't set, rather than crashing the whole run — useful when you only have keys for a subset of providers.
- **Judge output is schema-enforced.** `evaluator/judge.py` uses `.with_structured_output()` with a Pydantic model per task, so judge scores are always valid integers 1–5 plus a `reasoning` string, never free text to parse.

## Getting Started

Requires Python 3.10+ (developed and tested on 3.12).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # then fill in whichever provider keys you have
```

`.env` is loaded automatically via `python-dotenv` — no extra flags needed. Providers without a key set are skipped with a warning rather than failing the run. Ollama needs no key but assumes a local server at `http://localhost:11434`.

You can run everything through `uv` instead, if you have it installed — `uv run` will automatically use the existing `.venv`:

```bash
uv run python run_eval.py --task classification --providers anthropic
```

## Usage

```bash
python run_eval.py --task <classification|summarization|json_extraction> [options]
```

### CLI Flags

| Flag | Required | Default | Description |
|---|---|---|---|
| `--task` | yes | — | One of `classification`, `summarization`, `json_extraction` |
| `--providers` | no | all providers in `PROVIDER_MODELS` | Comma-separated provider names, e.g. `anthropic,groq` |
| `--judge` | no | `groq:llama-3.3-70b-versatile` | Any `"provider:model"` string accepted by `init_chat_model` — **not** a `--providers` shorthand (see note below) |
| `--dry-run` | no | off | Skip metrics and judge entirely; just invoke the models and print raw outputs + latency |

> **Note:** `--providers` uses the short keys defined in `PROVIDER_MODELS` (`anthropic`, `openai`, `groq`, `gemini`, `ollama`). `--judge` is passed straight through to `init_chat_model`, so it needs the full spec, e.g. `google_genai:gemini-2.5-flash`, not `gemini`.

### Metrics

Metrics are split into two layers: **deterministic** (cheap, run on every item) and **LLM judge** (run only on the subset deterministic metrics can't score). Each task uses a different combination.

#### Classification

| Metric | Layer | How it's calculated | What it evaluates |
|---|---|---|---|
| Accuracy | Deterministic | Exact string match (case-insensitive, trimmed) between predicted and expected label, averaged over labeled items | Overall correctness of the assigned label |
| Precision / Recall / F1 | Deterministic | `sklearn.metrics.precision_recall_fscore_support` with `average="weighted"`, computed only over items with a non-null `expected` label | Per-class correctness, weighted by class frequency, so one dominant class doesn't hide poor performance on minority labels |
| Judge — `label_quality` (1–5) | LLM judge | Judge model rates how well-justified the predicted label is, given the text — invoked **only** on items where `expected` is `null` in the dataset | Label quality where there is no ground truth to compare against (ambiguous or subjective text) |

Items with `expected: null` are excluded from accuracy/precision/recall/F1 (there's nothing to compare against) and routed to the judge instead.

#### JSON Extraction

| Metric | Layer | How it's calculated | What it evaluates |
|---|---|---|---|
| `parse_success_rate` | Deterministic | Fraction of responses where `json.loads()` succeeds | Whether the model reliably returns syntactically valid JSON at all |
| `schema_compliance_rate` | Deterministic | Fraction of responses that both parse **and** validate against `dataset/json_extraction_schema.json` via the `jsonschema` library | Whether the JSON has the right shape — required keys present, correct types, no extra keys |
| Judge — `semantic_correctness` (1–5) | LLM judge | Judge model compares the extracted JSON against the source text — invoked **only** on items that are schema-valid | Whether the *values* are actually correct (right name, right amount, etc.), which schema validation alone can't tell you — a schema-valid extraction can still contain fabricated or wrong field values |

Parse and schema-compliance rates are computed over **all** items (denominator = total items), so a low `parse_success_rate` naturally caps `schema_compliance_rate` too.

#### Summarization

| Metric | Layer | How it's calculated | What it evaluates |
|---|---|---|---|
| ROUGE-L | Deterministic | `rouge_score.RougeScorer(["rougeL"], use_stemmer=True)`, F-measure of the longest common subsequence between summary and reference, averaged over items with a non-null `expected` | Lexical overlap / recall of key phrasing against a reference summary |
| BERTScore F1 | Deterministic | `bert_score.score()` — cosine similarity between contextual embeddings of the summary and reference, averaged over items with a non-null `expected` | Semantic similarity to the reference, catching paraphrases that ROUGE's surface-level matching misses |
| Judge — `faithfulness` (1–5) | LLM judge | Judge model checks whether every claim in the summary is supported by the source text — invoked on **all** items, with or without a reference | Hallucination: neither ROUGE nor BERTScore can detect a summary that's fluent and on-topic but asserts something the source never said |
| Judge — `conciseness` (1–5) | LLM judge | Judge model rates how tight the summary is (no redundant or unnecessary content) | Verbosity, independent of faithfulness |

Faithfulness and conciseness are judged for every item regardless of whether a reference summary exists, since they're properties of the summary itself, not a comparison to a reference.

### Composite Score

Each `(prompt variant, provider)` combination gets one composite score for ranking, computed as a **50/50 blend** of its deterministic average and its judge average (each rescaled to 0–1):

- **Deterministic average** — `f1` (classification), `mean(parse_success_rate, schema_compliance_rate)` (json_extraction), `mean(rouge_l, bert_score_f1)` (summarization).
- **Judge average** — mean judge score(s) rescaled from 1–5 to 0–1, over whichever items were judged for that group.
- If only one side has data (e.g. a classification run with no ambiguous items, so nothing went to the judge), the composite falls back to whichever side is available rather than penalizing the missing half.

The leaderboard is sorted by composite score, descending.

### Adding Prompts, Datasets, and Providers

- **New prompt variant**: drop a new `.txt` file into `prompts/{task}/`. It's loaded automatically and must use `{input}` as the only placeholder — escape any literal `{` / `}` in the prompt text (e.g. JSON examples) as `{{` / `}}`, since the file is passed through `str.format()`.
- **New dataset item**: append to `dataset/{task}.json` following the existing `{"id", "input", "expected"}` shape. Use `"expected": null` to mark an item for judge-only scoring.
- **New provider**: add a `"provider": "langchain_provider:model_name"` entry to `PROVIDER_MODELS` in `evaluator/models.py`, plus its required env var (or `None`) to `REQUIRED_API_KEYS`.

## Examples

All outputs below are real runs against the sample data in this repo (Groq as both the model provider and the judge). Your own numbers will vary by provider/model.

### 1. Dry run — inspect raw model outputs before scoring

```bash
python run_eval.py --task classification --providers groq --dry-run
```

```
                   Dry run: classification
┏━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━┓
┃ Variant    ┃ Provider ┃ ID      ┃ Latency (s) ┃ Raw Output ┃
┡━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━┩
│ v1_basic   │ groq     │ cls-001 │ 0.43        │ positive   │
│ v1_basic   │ groq     │ cls-002 │ 0.24        │ negative   │
│ v1_basic   │ groq     │ cls-003 │ 0.23        │ neutral    │
│ v1_basic   │ groq     │ cls-004 │ 0.90        │ negative   │
│ v1_basic   │ groq     │ cls-005 │ 0.24        │ positive   │
│ v1_basic   │ groq     │ cls-006 │ 0.23        │ neutral    │
│ v1_basic   │ groq     │ cls-007 │ 0.30        │ neutral    │
│ v1_basic   │ groq     │ cls-008 │ 0.22        │ neutral    │
│ v2_fewshot │ groq     │ cls-001 │ 0.25        │ positive   │
│ v2_fewshot │ groq     │ cls-002 │ 0.24        │ negative   │
│ v2_fewshot │ groq     │ cls-003 │ 0.24        │ neutral    │
│ v2_fewshot │ groq     │ cls-004 │ 0.36        │ neutral    │
│ v2_fewshot │ groq     │ cls-005 │ 0.22        │ positive   │
│ v2_fewshot │ groq     │ cls-006 │ 0.25        │ neutral    │
│ v2_fewshot │ groq     │ cls-007 │ 0.49        │ neutral    │
│ v2_fewshot │ groq     │ cls-008 │ 0.29        │ neutral    │
└────────────┴──────────┴─────────┴─────────────┴────────────┘
```

Note `cls-007`/`cls-008` have `expected: null` in the dataset — no accuracy/F1 to compute on them, so they'll go to the judge instead (see next example).

### 2. Full run — classification

```bash
python run_eval.py --task classification --providers groq --judge groq:llama-3.3-70b-versatile
```

```
                                     Leaderboard: classification
┏━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃ Variant    ┃ Provider ┃ Accuracy ┃ Precision ┃ Recall ┃ F1    ┃ Judge (label_quality) ┃ Composite ┃
┡━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━┩
│ v1_basic   │ groq     │ 1.000    │ 1.000     │ 1.000  │ 1.000 │ 0.900                 │ 0.950     │
│ v2_fewshot │ groq     │ 0.833    │ 0.889     │ 0.833  │ 0.822 │ 0.800                 │ 0.811     │
└────────────┴──────────┴──────────┴───────────┴────────┴───────┴───────────────────────┴───────────┘
Saved results to /Users/juanestebanrozourbina/Desktop/projects/prompt-eval/results/run_classification_20260705T234558Z.json
```

`v1_basic` wins here: perfect accuracy on the labeled items, and the judge also rated its labels on the two ambiguous (`expected: null`) items higher than `v2_fewshot`'s.

### 3. Full run — JSON extraction

```bash
python run_eval.py --task json_extraction --providers groq --judge groq:llama-3.3-70b-versatile
```

```
                           Leaderboard: json_extraction
┏━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃ Variant   ┃ Provider ┃ Parse Rate ┃ Schema Rate ┃ Judge (semantic) ┃ Composite ┃
┡━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━┩
│ v1_basic  │ groq     │ 1.000      │ 1.000       │ 1.000            │ 1.000     │
│ v2_schema │ groq     │ 1.000      │ 1.000       │ 1.000            │ 1.000     │
└───────────┴──────────┴────────────┴─────────────┴──────────────────┴───────────┘
Saved results to /Users/juanestebanrozourbina/Desktop/projects/prompt-eval/results/run_json_extraction_20260705T234629Z.json
```

Both variants tie perfectly on this small, unambiguous sample dataset — a good sign to add harder/noisier extraction examples if you want the two prompts to differentiate.

### 4. Full run — summarization

```bash
python run_eval.py --task summarization --providers groq --judge groq:llama-3.3-70b-versatile
```

```
                               Leaderboard: summarization
┏━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━┓
┃ Variant    ┃ Provider ┃ ROUGE-L ┃ BERTScore F1 ┃ Judge (faithful/concise) ┃ Composite ┃
┡━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━┩
│ v2_concise │ groq     │ 0.591   │ 0.951        │ 1.000                    │ 0.885     │
│ v1_basic   │ groq     │ 0.579   │ 0.950        │ 0.960                    │ 0.862     │
└────────────┴──────────┴─────────┴──────────────┴──────────────────────────┴───────────┘
Saved results to /Users/juanestebanrozourbina/Desktop/projects/prompt-eval/results/run_summarization_20260705T234735Z.json
```

> First run only: `bert-score` downloads its underlying model (`roberta-large`, ~1.4 GB) from the Hugging Face Hub the first time it's used, which prints some one-off `transformers`/`huggingface_hub` loading logs before the table. Subsequent runs are cached and quiet.

`v2_concise` edges out `v1_basic` — similar lexical/semantic overlap with the reference, but the judge scored it as more faithful and more concise, which is exactly the property ROUGE/BERTScore can't see on their own.

### 5. Graceful degradation — unrecognized provider name

```bash
python run_eval.py --task classification --providers foo --dry-run
```

```
WARNING:evaluator.models:Unknown provider 'foo', skipping.
No providers available (missing API keys or unreachable). Check your .env file against .env.example.
```

### 6. Graceful degradation — missing API key

```bash
# with ANTHROPIC_API_KEY absent from the environment/.env
python run_eval.py --task classification --providers anthropic --dry-run
```

```
WARNING:evaluator.models:Skipping provider 'anthropic': missing ANTHROPIC_API_KEY in environment.
No providers available (missing API keys or unreachable). Check your .env file against .env.example.
```

In both cases the run exits cleanly with a clear message rather than a stack trace. If you pass multiple providers and only some are missing keys, the ones that are configured still run — the whole run only aborts when *none* of the requested providers are usable.

## Project Status

Actively developed. Sample datasets and prompt variants are illustrative starting points — swap in real evaluation data for production use.
