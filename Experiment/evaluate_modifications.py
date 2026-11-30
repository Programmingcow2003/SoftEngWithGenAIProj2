#!/usr/bin/env python3
"""
Step 4: Automated test runner for LLM-modified code.

Reads:
  - test_cases.csv     (10 original_requirements + 5 new_feature tests per program)
  - modified_gpt.csv          (from run_modifications.py)
  - modified_claude.csv       (from run_modifications.py)
  - modified_qwen.csv         (from run_modifications.py)

Writes:
  - evaluation_results.csv       (1 row per trial: counts of original & modification tests passed)
  - evaluation_test_details.csv  (optional, 1 row per individual test case execution)

Requirements:
  pip install pandas numpy

Usage:
  python evaluate_modifications.py
  python evaluate_modifications.py --input-dir results --output-csv evaluation_results.csv
  python evaluate_modifications.py --models gpt claude
  python evaluate_modifications.py --no-details
"""

import argparse
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TESTS_CSV = "test_cases.csv"
OUTPUT_CSV = "evaluation_results.csv"
DETAILS_CSV = "evaluation_test_details.csv"

MODIFIED_FILES = {
    "gpt": "modified_gpt.csv",
    "claude": "modified_claude.csv",
    "qwen": "modified_qwen.csv",
}

TRIAL_TIMEOUT_SEC = 15.0
SINGLE_TEST_TIMEOUT_SEC = 5.0


# ---------------------------------------------------------------------------
# Isolated Subprocess Worker
# ---------------------------------------------------------------------------
WORKER_CODE = r"""
import json
import sys
import traceback

payload = json.loads(sys.stdin.read())
func_source = payload["func_source"]
tests = payload["tests"]

results = []

# Check syntax upfront so we can report syntax_valid cleanly
syntax_valid = True
syntax_err = ""
try:
    compile(func_source, "<candidate_code>", "exec")
except Exception as exc:
    syntax_valid = False
    syntax_err = f"{type(exc).__name__}: {exc}"

for t in tests:
    if not syntax_valid:
        results.append({
            "test_id": t["test_id"],
            "test_group": t["test_group"],
            "requirement_mapped": t["requirement_mapped"],
            "passed": False,
            "error_type": "SyntaxError",
            "error_message": syntax_err,
        })
        continue

    ns = {}
    try:
        exec(t["test_code"], ns)
        ns[t["test_name"]](func_source)
        results.append({
            "test_id": t["test_id"],
            "test_group": t["test_group"],
            "requirement_mapped": t["requirement_mapped"],
            "passed": True,
            "error_type": "",
            "error_message": "",
        })
    except Exception as exc:
        results.append({
            "test_id": t["test_id"],
            "test_group": t["test_group"],
            "requirement_mapped": t["requirement_mapped"],
            "passed": False,
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:300],
        })

sys.stdout.write(json.dumps({"syntax_valid": syntax_valid, "results": results}))
"""


def clean_candidate_code(code: str) -> str:
    """Strip outer markdown fences and normalize leading indentation."""
    if not isinstance(code, str):
        return ""
    text = code.strip()
    m = re.match(r"^```(?:python)?\s*\n(.*?)\n```$", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1)
    return textwrap.dedent(text).strip()


def _run_worker(func_source: str, tests: list[dict], timeout: float) -> tuple[bool, list[dict]]:
    payload = json.dumps({"func_source": func_source, "tests": tests})
    proc = subprocess.run(
        [sys.executable, "-c", WORKER_CODE],
        input=payload,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()[:300]
        return False, [
            {
                "test_id": t["test_id"],
                "test_group": t["test_group"],
                "requirement_mapped": t["requirement_mapped"],
                "passed": False,
                "error_type": "SubprocessError",
                "error_message": err,
            }
            for t in tests
        ]
    data = json.loads(proc.stdout)
    return bool(data["syntax_valid"]), data["results"]


def run_tests_for_trial(
    func_source: str,
    tests: list[dict],
    trial_timeout: float = TRIAL_TIMEOUT_SEC,
    single_timeout: float = SINGLE_TEST_TIMEOUT_SEC,
) -> tuple[bool, list[dict]]:
    """Run all tests for one trial in a subprocess; fall back per-test on timeout."""
    if not func_source:
        return False, [
            {
                "test_id": t["test_id"],
                "test_group": t["test_group"],
                "requirement_mapped": t["requirement_mapped"],
                "passed": False,
                "error_type": "EmptyCodeError",
                "error_message": "Candidate code is empty",
            }
            for t in tests
        ]

    try:
        return _run_worker(func_source, tests, timeout=trial_timeout)
    except subprocess.TimeoutExpired:
        # Isolate which individual test(s) timed out
        all_results = []
        syntax_valid = True
        for t in tests:
            try:
                sv, res = _run_worker(func_source, [t], timeout=single_timeout)
                syntax_valid = syntax_valid and sv
                all_results.extend(res)
            except subprocess.TimeoutExpired:
                all_results.append(
                    {
                        "test_id": t["test_id"],
                        "test_group": t["test_group"],
                        "requirement_mapped": t["requirement_mapped"],
                        "passed": False,
                        "error_type": "TimeoutError",
                        "error_message": f"Timed out after {single_timeout}s",
                    }
                )
        return syntax_valid, all_results


# ---------------------------------------------------------------------------
# Evaluation Pipeline
# ---------------------------------------------------------------------------
def evaluate_all(
    tests_df: pd.DataFrame,
    input_dir: Path,
    models: list[str],
    trial_timeout: float,
    single_timeout: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    tests_by_pid: dict[str, list[dict]] = {}
    for pid, grp in tests_df.groupby("program_id"):
        tests_by_pid[str(pid)] = grp[
            ["test_id", "test_group", "requirement_mapped", "test_name", "test_code"]
        ].to_dict("records")

    summary_rows = []
    detail_rows = []

    for model_key in models:
        csv_path = input_dir / MODIFIED_FILES[model_key]
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing modified output CSV: {csv_path}. Run run_modifications.py first."
            )

        mod_df = pd.read_csv(csv_path)
        print(f"\n=== Evaluating {model_key.upper()} ({csv_path.name}, {len(mod_df)} trials) ===")

        for _, row in mod_df.iterrows():
            pid = str(row["program_id"])
            fname = str(row.get("function_name", ""))
            doc_cond = str(row.get("doc_condition", ""))
            req_model = str(row.get("requested_model", ""))
            res_model = str(row.get("resolved_model", ""))
            candidate_code = clean_candidate_code(row.get("code", ""))

            prog_tests = tests_by_pid.get(pid, [])
            syntax_valid, results = run_tests_for_trial(
                candidate_code,
                prog_tests,
                trial_timeout=trial_timeout,
                single_timeout=single_timeout,
            )

            orig_res = [r for r in results if r["test_group"] == "original_requirements"]
            mod_res = [r for r in results if r["test_group"] == "new_feature"]

            orig_passed = sum(1 for r in orig_res if r["passed"])
            orig_total = len(orig_res)
            mod_passed = sum(1 for r in mod_res if r["passed"])
            mod_total = len(mod_res)

            total_passed = orig_passed + mod_passed
            total_tests = orig_total + mod_total

            failed_orig = [r["test_id"] for r in orig_res if not r["passed"]]
            failed_mod = [r["test_id"] for r in mod_res if not r["passed"]]

            err_samples = [
                f"{r['test_id']}: {r['error_type']}({r['error_message']})"
                for r in results
                if not r["passed"]
            ][:3]

            summary_rows.append(
                {
                    "model_family": model_key,
                    "requested_model": req_model,
                    "resolved_model": res_model,
                    "doc_condition": doc_cond,
                    "program_id": pid,
                    "function_name": fname,
                    "syntax_valid": syntax_valid,
                    "orig_passed": orig_passed,
                    "orig_total": orig_total,
                    "orig_pass_rate": round(orig_passed / orig_total, 4) if orig_total else 0.0,
                    "orig_all_passed": (orig_passed == orig_total) if orig_total else False,
                    "mod_passed": mod_passed,
                    "mod_total": mod_total,
                    "mod_pass_rate": round(mod_passed / mod_total, 4) if mod_total else 0.0,
                    "mod_all_passed": (mod_passed == mod_total) if mod_total else False,
                    "total_passed": total_passed,
                    "total_tests": total_tests,
                    "total_pass_rate": round(total_passed / total_tests, 4) if total_tests else 0.0,
                    "all_passed": (total_passed == total_tests) if total_tests else False,
                    "failed_orig_tests": ";".join(failed_orig),
                    "failed_mod_tests": ";".join(failed_mod),
                    "error_summary": " | ".join(err_samples),
                }
            )

            for r in results:
                detail_rows.append(
                    {
                        "model_family": model_key,
                        "doc_condition": doc_cond,
                        "program_id": pid,
                        "function_name": fname,
                        "test_id": r["test_id"],
                        "test_group": r["test_group"],
                        "requirement_mapped": r["requirement_mapped"],
                        "passed": r["passed"],
                        "error_type": r["error_type"],
                        "error_message": r["error_message"],
                    }
                )

            print(
                f"  [{doc_cond:6s}] [{pid}] {fname:20s} | "
                f"orig: {orig_passed:2d}/{orig_total:2d} | "
                f"mod: {mod_passed:1d}/{mod_total:1d} | "
                f"all_passed={total_passed == total_tests}"
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(detail_rows)


def print_aggregate_summary(summary_df: pd.DataFrame) -> None:
    if summary_df.empty:
        return
    print("\n=== AGGREGATE SUMMARY (Model x Doc Condition) ===")
    agg = (
        summary_df.groupby(["model_family", "doc_condition"], sort=False)
        .agg(
            trials=("program_id", "count"),
            orig_passed=("orig_passed", "sum"),
            orig_total=("orig_total", "sum"),
            mod_passed=("mod_passed", "sum"),
            mod_total=("mod_total", "sum"),
            all_passed_trials=("all_passed", "sum"),
        )
        .reset_index()
    )
    agg["orig_pct"] = (100.0 * agg["orig_passed"] / agg["orig_total"]).round(1)
    agg["mod_pct"] = (100.0 * agg["mod_passed"] / agg["mod_total"]).round(1)
    agg["full_pass_pct"] = (100.0 * agg["all_passed_trials"] / agg["trials"]).round(1)
    print(agg.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run automated tests against model-modified code CSVs."
    )
    parser.add_argument("--tests-csv", default=TESTS_CSV, help="Path to test_cases.csv.")
    parser.add_argument(
        "--input-dir",
        default=".",
        help="Directory containing modified_gpt.csv, modified_claude.csv, modified_qwen.csv.",
    )
    parser.add_argument(
        "--output-csv",
        default=OUTPUT_CSV,
        help="Path to write per-trial evaluation results CSV.",
    )
    parser.add_argument(
        "--details-csv",
        default=DETAILS_CSV,
        help="Path to write per-test detailed results CSV.",
    )
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="Skip writing the per-test detailed CSV.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["gpt", "claude", "qwen"],
        default=["gpt", "claude", "qwen"],
        help="Which model output CSVs to evaluate (default: all three).",
    )
    parser.add_argument(
        "--trial-timeout",
        type=float,
        default=TRIAL_TIMEOUT_SEC,
        help="Timeout in seconds per trial subprocess (default: 15.0).",
    )
    parser.add_argument(
        "--single-timeout",
        type=float,
        default=SINGLE_TEST_TIMEOUT_SEC,
        help="Timeout in seconds per single test on fallback (default: 5.0).",
    )
    args = parser.parse_args()

    tests_df = pd.read_csv(args.tests_csv)
    summary_df, detail_df = evaluate_all(
        tests_df=tests_df,
        input_dir=Path(args.input_dir),
        models=args.models,
        trial_timeout=args.trial_timeout,
        single_timeout=args.single_timeout,
    )

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path, index=False)
    print(f"\nSaved trial results ({len(summary_df)} rows) to {out_path}")

    if not args.no_details:
        det_path = Path(args.details_csv)
        det_path.parent.mkdir(parents=True, exist_ok=True)
        detail_df.to_csv(det_path, index=False)
        print(f"Saved per-test details ({len(detail_df)} rows) to {det_path}")

    print_aggregate_summary(summary_df)


if __name__ == "__main__":
    main()
