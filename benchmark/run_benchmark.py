#!/usr/bin/env python3
"""Run LongBench prompts against a running vLLM instance with concurrency.

Usage:
    # Quick test (2 prompts per task, 2 concurrent):
    python benchmark/run_benchmark.py --quick

    # Full evaluation (25 prompts per task, 4 concurrent):
    python benchmark/run_benchmark.py --task all --concurrent 4 --prompts-per-task 25

    # Single task:
    python benchmark/run_benchmark.py --task narrativeqa --concurrent 2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DEFAULT_TASKS = ["narrativeqa", "qasper", "gov_report", "multifieldqa_en"]


def load_prompts(task: str) -> list[dict]:
    p = DATA_DIR / f"{task}.json"
    if not p.exists():
        print(f"Missing {p}. Run download_longbench.py first.", file=sys.stderr)
        return []
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def send_completion(
    session: requests.Session,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: int = 300,
) -> dict:
    t0 = time.perf_counter()
    try:
        resp = session.post(
            f"{base_url}/v1/completions",
            json={
                "model": model,
                "prompt": prompt,
                "max_tokens": max_tokens,
            },
            timeout=timeout,
        )
        elapsed = time.perf_counter() - t0
        if resp.status_code == 200:
            return {"status": "ok", "elapsed_s": elapsed, "resp": resp.json()}
        else:
            return {"status": "error", "elapsed_s": elapsed, "code": resp.status_code, "text": resp.text[:200]}
    except Exception as e:
        return {"status": "error", "elapsed_s": time.perf_counter() - t0, "error": str(e)[:200]}


def run_benchmark(
    tasks: list[str],
    base_url: str,
    model: str,
    concurrent: int,
    max_tokens: int,
    prompts_per_task: int,
    cooldown_s: int,
    gap_s: float,
    prefix_mode: bool = False,
) -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_prompts: list[dict] = []
    for task in tasks:
        prompts = load_prompts(task)
        all_prompts.extend(prompts[:prompts_per_task])

    # shuffle so different task types interleave naturally
    import random
    random.seed(42)
    random.shuffle(all_prompts)

    shared_prefix = ""
    if prefix_mode:
        shared_prefix = all_prompts[0]["prompt"]
        for p in all_prompts:
            p["prompt"] = shared_prefix + " " + p["prompt"]

    print(f"Running {len(all_prompts)} prompts (concurrent={concurrent}, max_tokens={max_tokens}, prefix_mode={prefix_mode})",
          file=sys.stderr)

    results: list[dict] = []
    t_start = time.perf_counter()
    t_last_submit = 0.0

    with ThreadPoolExecutor(max_workers=concurrent) as executor, \
         requests.Session() as session:
        futures = {}
        i = 0

        while i < len(all_prompts) or futures:
            # submit new prompts if we have capacity and it's time
            while i < len(all_prompts) and len(futures) < concurrent:
                if time.perf_counter() - t_last_submit >= gap_s or t_last_submit == 0.0:
                    prompt = all_prompts[i]
                    fut = executor.submit(
                        send_completion, session, base_url, model,
                        prompt["prompt"], max_tokens,
                    )
                    futures[fut] = {"idx": i, "task": prompt["task"], "prompt_len": len(prompt["prompt"])}
                    t_last_submit = time.perf_counter()
                    i += 1
                else:
                    break

            # collect finished futures
            done = [f for f in futures if f.done()]
            for f in done:
                info = futures.pop(f)
                result = f.result()
                result.update(info)
                results.append(result)
                status_icon = "." if result["status"] == "ok" else "x"
                sys.stderr.write(status_icon)
                sys.stderr.flush()

            time.sleep(0.1)

    t_end = time.perf_counter()
    print(file=sys.stderr)

    # wait for cooldown
    print(f"All {len(results)} requests done in {t_end - t_start:.1f}s. Cooling down {cooldown_s}s...",
          file=sys.stderr)
    time.sleep(cooldown_s)

    report = {
        "config": {
            "base_url": base_url, "model": model, "concurrent": concurrent,
            "max_tokens": max_tokens, "prompts_per_task": prompts_per_task,
            "tasks": tasks, "cooldown_s": cooldown_s, "gap_s": gap_s,
        },
        "total_prompts": len(all_prompts),
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "error": sum(1 for r in results if r["status"] != "ok"),
        "total_elapsed_s": t_end - t_start,
        "results": results,
    }

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = RESULTS_DIR / f"benchmark_{ts}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"Report saved to {out_path}", file=sys.stderr)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LongBench benchmark against vLLM")
    parser.add_argument("--task", type=str, default="all", help="Task name or 'all'")
    parser.add_argument("--base-url", type=str, default="http://localhost:8000")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--concurrent", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--prompts-per-task", type=int, default=25)
    parser.add_argument("--cooldown", type=int, default=60, help="Seconds to wait after all requests")
    parser.add_argument("--gap", type=float, default=1.0, help="Seconds between submissions")
    parser.add_argument("--prefix-mode", action="store_true", default=False, help="Two-phase: all prompts share first prompt's prefix for warmup testing")
    parser.add_argument("--quick", action="store_true", help="Quick test: 2 prompts, 2 concurrent")
    args = parser.parse_args()

    if args.quick:
        args.concurrent = 2
        args.prompts_per_task = 2
        args.max_tokens = 64
        args.cooldown = 15

    tasks = DEFAULT_TASKS if args.task == "all" else [args.task]
    run_benchmark(
        tasks=tasks,
        base_url=args.base_url,
        model=args.model,
        concurrent=args.concurrent,
        max_tokens=args.max_tokens,
        prompts_per_task=args.prompts_per_task,
        cooldown_s=args.cooldown,
        gap_s=args.gap,
        prefix_mode=args.prefix_mode,
    )


if __name__ == "__main__":
    main()
