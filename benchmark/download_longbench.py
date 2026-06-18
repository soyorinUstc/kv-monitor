#!/usr/bin/env python3
"""Download LongBench dataset from HuggingFace and extract prompts.

Usage:
    python benchmark/download_longbench.py
    python benchmark/download_longbench.py --tasks narrativeqa qasper
"""

import argparse
import json
import os
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
TASKS = ["narrativeqa", "qasper", "gov_report", "multifieldqa_en"]
PROMPTS_PER_TASK = 25


def download_longbench(output_dir: Path, tasks: list[str]) -> dict[str, list[dict]]:
    try:
        from datasets import load_dataset
    except ImportError:
        print("pip install datasets", file=sys.stderr)
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, list[dict]] = {}

    for task in tasks:
        print(f"Downloading {task}...", file=sys.stderr)
        try:
            ds = load_dataset("THUDM/LongBench", task, split="test", trust_remote_code=True)
        except Exception as e1:
            # some tasks use "validation" split
            try:
                ds = load_dataset("THUDM/LongBench", task, split="validation", trust_remote_code=True)
            except Exception as e2:
                print(f"  FAILED: test={e1} valid={e2}", file=sys.stderr)
                continue

        task_prompts: list[dict] = []
        for i, row in enumerate(ds):
            if i >= PROMPTS_PER_TASK:
                break
            prompt_text = str(row.get("input", row.get("context", "")))
            if len(prompt_text) < 50:
                continue
            task_prompts.append({
                "task": task,
                "idx": i,
                "prompt": prompt_text,
                "answers": row.get("answers", []),
            })

        out_path = output_dir / f"{task}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(task_prompts, f, ensure_ascii=False, indent=2)
        records[task] = task_prompts
        print(f"  Saved {len(task_prompts)} prompts to {out_path}", file=sys.stderr)

    return records


def load_cached_prompts(data_dir: Path, tasks: list[str]) -> dict[str, list[dict]]:
    records: dict[str, list[dict]] = {}
    for task in tasks:
        p = data_dir / f"{task}.json"
        if p.exists():
            with open(p, encoding="utf-8") as f:
                records[task] = json.load(f)
    return records


def main() -> None:
    global PROMPTS_PER_TASK
    parser = argparse.ArgumentParser(description="Download LongBench prompts")
    parser.add_argument("--tasks", nargs="*", default=TASKS, help="Task names")
    parser.add_argument("--prompts-per-task", type=int, default=PROMPTS_PER_TASK)
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    args = parser.parse_args()
    PROMPTS_PER_TASK = args.prompts_per_task

    if not args.force:
        cached = load_cached_prompts(DATA_DIR, args.tasks)
        if len(cached) == len(args.tasks):
            print(f"All {len(args.tasks)} tasks cached in {DATA_DIR}", file=sys.stderr)
            return

    download_longbench(DATA_DIR, args.tasks)


if __name__ == "__main__":
    main()
