#!/usr/bin/env python3
"""
Step 2: Run code modification + documentation update trials across
all 5 documentation conditions (none, human, gpt, claude, qwen) for each
of the 3 modifying models (GPT, Claude, Qwen).

Reads:
  - experiment_dataset.csv  (original_code, human_documentation, modification_task)
  - docs_gpt.csv                   (generated_documentation from Step 1)
  - docs_claude.csv                (generated_documentation from Step 1)
  - docs_qwen.csv                  (generated_documentation from Step 1)

Writes 3 CSVs (one per modifying model, 50 rows each = 10 programs x 5 doc conditions):
  - modified_gpt.csv
  - modified_claude.csv
  - modified_qwen.csv

Column order in each output CSV:
  Col 1: code          (modified Python function)
  Col 2: documentation (updated documentation including the new task)
  Col 3+: metadata     (program_id, function_name, doc_condition, model_family,
                        requested_model, resolved_model, temperature, prompt,
                        raw_response, timestamp_utc)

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
  python run_modifications.py --dry-run
  python run_modifications.py
  python run_modifications.py --models gpt claude
  python run_modifications.py --models qwen --qwen-model Qwen/Qwen3-Coder-30B-A3B-Instruct
"""

import argparse
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Configuration (pin exact model versions to match Step 1)
# ---------------------------------------------------------------------------
DATASET_CSV = "experiment_dataset.csv"
NUM_PROGRAMS = 10  # First 10 programs (10 x 5 conditions = 50 trials per model)

DOC_CONDITIONS = ["none", "human", "gpt", "claude", "qwen"]

STEP1_DOC_FILES = {
    "gpt": "docs_gpt.csv",
    "claude": "docs_claude.csv",
    "qwen": "docs_qwen.csv",
}

GPT_MODEL = "gpt-6.2-sol"
CLAUDE_MODEL = "claude-sonnet-5-5"
QWEN_MODEL = "qwen3-coder:30b"

TEMPERATURE = 0.0
MAX_TOKENS = 4096

OUTPUT_FILES = {
    "gpt": "modified_gpt.csv",
    "claude": "modified_claude.csv",
    "qwen": "modified_qwen.csv",
}


# ---------------------------------------------------------------------------
# Prompt Builder & Response Parser
# ---------------------------------------------------------------------------
def build_modification_prompt(
    original_code: str,
    modification_task: str,
    documentation: str | None,
) -> str:
    """Build a stateless Step 2 prompt without leaking original_requirements or tests."""
    if documentation:
        doc_section = (
            "Existing Documentation:\n"
            f"{documentation}\n\n"
            "Instructions:\n"
            "1. Modify the Python function to implement the modification task below while "
            "preserving its existing behavior as documented.\n"
            "2. Add on to the existing documentation so that it also accurately covers the "
            "new/modified functionality.\n"
        )
    else:
        doc_section = (
            "Instructions:\n"
            "1. Modify the Python function to implement the modification task below while "
            "preserving its existing behavior.\n"
            "2. Write documentation for the modified function that includes the new/modified "
            "functionality.\n"
        )

    return (
        f"{doc_section}\n"
        f"Modification Task:\n{modification_task}\n\n"
        f"Original Python Function:\n```python\n{original_code}\n```\n\n"
        "Respond using ONLY the following XML-style tags with no extra text outside them:\n"
        "<CODE>\n"
        "# full modified Python function here\n"
        "</CODE>\n"
        "<DOCUMENTATION>\n"
        "updated documentation here\n"
        "</DOCUMENTATION>"
    )


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    m = re.match(r"^```(?:python)?\s*\n(.*?)\n```$", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text


def parse_response(raw_text: str) -> tuple[str, str]:
    """Extract (code, documentation) from XML tags, with markdown-fence fallback."""
    code_match = re.search(r"<CODE>\s*(.*?)\s*</CODE>", raw_text, flags=re.DOTALL | re.IGNORECASE)
    doc_match = re.search(
        r"<DOCUMENTATION>\s*(.*?)\s*</DOCUMENTATION>", raw_text, flags=re.DOTALL | re.IGNORECASE
    )

    if code_match and doc_match:
        return _strip_code_fence(code_match.group(1)), doc_match.group(1).strip()

    # Fallback: extract first python code block as code, remainder as documentation
    fence_match = re.search(r"```(?:python)?\s*\n(.*?)\n```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        code = fence_match.group(1).strip()
        doc = (raw_text[: fence_match.start()] + raw_text[fence_match.end() :]).strip()
        return code, doc

    return raw_text.strip(), ""


# ---------------------------------------------------------------------------
# Model Callers (fresh, stateless session per trial)
# ---------------------------------------------------------------------------
def call_gpt(prompt: str, model: str) -> tuple[str, str]:
    from openai import OpenAI

    client = OpenAI()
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

    client = anthropic.Anthropic()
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
# Documentation Loader
# ---------------------------------------------------------------------------
def load_step1_docs(docs_dir: Path) -> dict[str, dict[str, str]]:
    """Load generated documentation lookup {model_key: {program_id: doc_text}}."""
    docs_by_source: dict[str, dict[str, str]] = {}
    for source_key, filename in STEP1_DOC_FILES.items():
        path = docs_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"Missing Step 1 documentation CSV: {path}. Run generate_docs.py first."
            )
        doc_df = pd.read_csv(path)
        docs_by_source[source_key] = dict(
            zip(doc_df["program_id"], doc_df["generated_documentation"].fillna(""))
        )
    return docs_by_source


# ---------------------------------------------------------------------------
# Trial Runner
# ---------------------------------------------------------------------------
def run_for_modifying_model(
    dataset_df: pd.DataFrame,
    step1_docs: dict[str, dict[str, str]],
    model_key: str,
    model_id: str,
    caller,
    output_path: Path,
    dry_run: bool = False,
) -> None:
    rows = []
    total = len(dataset_df) * len(DOC_CONDITIONS)
    print(f"\n=== Modifying Model: {model_key.upper()} ({model_id}) | {total} trials ===")

    for condition in DOC_CONDITIONS:
        for _, row in dataset_df.iterrows():
            pid = row["program_id"]
            fname = row["function_name"]
            orig_code = row["original_code"]
            mod_task = row["modification_task"]

            if condition == "none":
                input_doc = None
            elif condition == "human":
                input_doc = row["human_documentation"]
            else:
                input_doc = step1_docs[condition][pid]

            prompt = build_modification_prompt(orig_code, mod_task, input_doc)

            if dry_run:
                raw_response = (
                    f"<CODE>\n{orig_code}\n</CODE>\n"
                    f"<DOCUMENTATION>\n"
                    f"[DRY RUN] {model_id} updated docs for {pid} ({fname}) "
                    f"under condition='{condition}'.\n"
                    f"</DOCUMENTATION>"
                )
                resolved_model = model_id
            else:
                raw_response, resolved_model = caller(prompt, model_id)

            modified_code, updated_doc = parse_response(raw_response)

            # Column 1 = code, Column 2 = documentation, followed by tracking metadata
            rows.append(
                {
                    "code": modified_code,
                    "documentation": updated_doc,
                    "program_id": pid,
                    "function_name": fname,
                    "doc_condition": condition,
                    "model_family": model_key,
                    "requested_model": model_id,
                    "resolved_model": resolved_model,
                    "temperature": TEMPERATURE,
                    "prompt": prompt,
                    "raw_response": raw_response,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            print(
                f"  [{condition:6s}] [{pid}] {fname} -> "
                f"code={len(modified_code)} chars, doc={len(updated_doc)} chars"
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_path, index=False)
    print(f"Saved {len(out_df)} rows to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Step 2 modification + doc-update trials across 5 doc conditions."
    )
    parser.add_argument("--dataset", default=DATASET_CSV, help="Path to experiment dataset CSV.")
    parser.add_argument(
        "--docs-dir",
        default=".",
        help="Directory containing docs_gpt.csv, docs_claude.csv, docs_qwen.csv.",
    )
    parser.add_argument("--output-dir", default=".", help="Directory for output CSVs.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["gpt", "claude", "qwen"],
        default=["gpt", "claude", "qwen"],
        help="Which modifying models to run (default: all three).",
    )
    parser.add_argument("--gpt-model", default=GPT_MODEL, help="Override GPT model ID.")
    parser.add_argument("--claude-model", default=CLAUDE_MODEL, help="Override Claude model ID.")
    parser.add_argument("--qwen-model", default=QWEN_MODEL, help="Override Qwen model ID.")
    parser.add_argument(
        "--num-programs",
        type=int,
        default=NUM_PROGRAMS,
        help="Number of programs from dataset to run (default: 10).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Test end-to-end loading, prompting, parsing, and CSV output without API calls.",
    )
    args = parser.parse_args()

    dataset_df = pd.read_csv(args.dataset)
    if args.num_programs is not None:
        dataset_df = dataset_df.head(args.num_programs).copy()

    step1_docs = load_step1_docs(Path(args.docs_dir))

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
        run_for_modifying_model(
            dataset_df=dataset_df,
            step1_docs=step1_docs,
            model_key=model_key,
            model_id=model_id,
            caller=caller,
            output_path=output_path,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
