#!/usr/bin/env python3
"""
Step 1: Generate documentation for the 10 original Python programs
using a pinned GPT model, Claude model, and Qwen model.

Reads `experiment_dataset.csv` and writes one CSV per model:
  - docs_gpt.csv
  - docs_claude.csv
  - docs_qwen.csv

Requirements:
  pip install pandas openai anthropic

Environment variables:
  OPENAI_API_KEY       - OpenAI API key (for GPT)
  ANTHROPIC_API_KEY    - Anthropic API key (for Claude)
  QWEN_BASE_URL        - OpenAI-compatible endpoint for Qwen
                         (default: http://localhost:11434/v1 for Ollama;
                          use http://localhost:8000/v1 for vLLM)
  QWEN_API_KEY         - API key for Qwen endpoint (default: "not-needed" for local)

Usage:
  python generate_docs.py --dry-run
  python generate_docs.py
  python generate_docs.py --models gpt claude
  python generate_docs.py --models qwen
"""

import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Configuration (pin exact model versions for reproducibility)
# ---------------------------------------------------------------------------
INPUT_CSV = "experiment_dataset.csv"
NUM_PROGRAMS = 10  # First 10 original programs from the dataset (set to None for all)
BASE_PROMPT = "create documentation for this function"
INCLUDE_REQUIREMENTS = False  # Set True to also pass `original_requirements` (Proposal Step 1)

GPT_MODEL = "gpt-6.2-sol"
CLAUDE_MODEL = "claude-sonnet-5-5"
QWEN_MODEL = "qwen3-coder:30b"  # For vLLM use e.g. "Qwen/Qwen3-Coder-30B-A3B-Instruct"

TEMPERATURE = 0.0
MAX_TOKENS = 2048

OUTPUT_FILES = {
    "gpt": "docs_gpt.csv",
    "claude": "docs_claude.csv",
    "qwen": "docs_qwen.csv",
}


# ---------------------------------------------------------------------------
# Prompt Builder
# ---------------------------------------------------------------------------
def build_prompt(code: str, requirements: str | None = None) -> str:
    prompt = f"{BASE_PROMPT}\n\n```python\n{code}\n```"
    if INCLUDE_REQUIREMENTS and requirements:
        prompt += f"\n\nRequirements:\n{requirements}"
    return prompt


# ---------------------------------------------------------------------------
# Model Callers (fresh, stateless session per program)
# ---------------------------------------------------------------------------
def call_gpt(prompt: str, model: str) -> tuple[str, str]:
    from openai import OpenAI

    client = OpenAI()  # Reads OPENAI_API_KEY
    response = client.chat.completions.create(
        model=model,
        temperature=TEMPERATURE,
        max_completion_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.choices[0].message.content or ""
    resolved_model = getattr(response, "model", model)
    return text.strip(), resolved_model


def call_claude(prompt: str, model: str) -> tuple[str, str]:
    import anthropic

    client = anthropic.Anthropic()  # Reads ANTHROPIC_API_KEY
    response = client.messages.create(
        model=model,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    text_blocks = [
        block.text for block in response.content if getattr(block, "type", None) == "text"
    ]
    text = "\n".join(text_blocks)
    resolved_model = getattr(response, "model", model)
    return text.strip(), resolved_model


def call_qwen(prompt: str, model: str) -> tuple[str, str]:
    from openai import OpenAI

    base_url = os.getenv("QWEN_BASE_URL", "http://localhost:11434/v1")
    api_key = os.getenv("QWEN_API_KEY", "not-needed")
    client = OpenAI(base_url=base_url, api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.choices[0].message.content or ""
    resolved_model = getattr(response, "model", model)
    return text.strip(), resolved_model


MODEL_CONFIG = {
    "gpt": (GPT_MODEL, call_gpt),
    "claude": (CLAUDE_MODEL, call_claude),
    "qwen": (QWEN_MODEL, call_qwen),
}


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def run_for_model(
    df: pd.DataFrame,
    model_key: str,
    model_id: str,
    caller,
    output_path: Path,
    dry_run: bool = False,
) -> None:
    rows = []
    print(f"\n=== Running {model_key.upper()} ({model_id}) on {len(df)} programs ===")

    for _, row in df.iterrows():
        pid = row["program_id"]
        fname = row["function_name"]
        code = row["original_code"]
        reqs = row["original_requirements"] if "original_requirements" in row else None
        prompt = build_prompt(code, reqs)

        if dry_run:
            doc_text = f"[DRY RUN] Would generate docs for {pid} ({fname}) using {model_id}"
            resolved_model = model_id
        else:
            doc_text, resolved_model = caller(prompt, model_id)

        rows.append(
            {
                "program_id": pid,
                "function_name": fname,
                "domain": row.get("domain", ""),
                "model_family": model_key,
                "requested_model": model_id,
                "resolved_model": resolved_model,
                "temperature": TEMPERATURE,
                "prompt": prompt,
                "original_code": code,
                "generated_documentation": doc_text,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        print(f"  [{pid}] {fname} -> done ({len(doc_text)} chars)")

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_path, index=False)
    print(f"Saved {len(out_df)} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate documentation CSVs for GPT, Claude, and Qwen."
    )
    parser.add_argument("--input", default=INPUT_CSV, help="Path to experiment dataset CSV.")
    parser.add_argument("--output-dir", default=".", help="Directory for output CSVs.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["gpt", "claude", "qwen"],
        default=["gpt", "claude", "qwen"],
        help="Which model families to run (default: all three).",
    )
    parser.add_argument("--gpt-model", default=GPT_MODEL, help="Override GPT model ID.")
    parser.add_argument("--claude-model", default=CLAUDE_MODEL, help="Override Claude model ID.")
    parser.add_argument("--qwen-model", default=QWEN_MODEL, help="Override Qwen model ID.")
    parser.add_argument(
        "--num-programs",
        type=int,
        default=NUM_PROGRAMS,
        help="Number of original programs to process (default: 10).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test CSV loading and output generation without calling any model APIs.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if args.num_programs is not None:
        df = df.head(args.num_programs).copy()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overrides = {
        "gpt": args.gpt_model,
        "claude": args.claude_model,
        "qwen": args.qwen_model,
    }

    for model_key in args.models:
        _, caller = MODEL_CONFIG[model_key]
        model_id = overrides[model_key]
        output_path = out_dir / OUTPUT_FILES[model_key]
        run_for_model(df, model_key, model_id, caller, output_path, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
