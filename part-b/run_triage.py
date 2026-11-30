"""Triage a batch of complaints with Qwen and write one JSON line per complaint,
plus a run summary (config, prompt, token and latency stats) for benchmarking.

Resumable: complaints already in the output file are skipped. Examples:
    python run_triage.py                                   # all 500
    python run_triage.py --limit 3                         # smoke test
    python run_triage.py --ids data/gold_labels.csv        # only the gold set
    python run_triage.py --no-rules --out results/qwen_no_rules/qwen_no_rules.jsonl   # ablation
Outputs (for --out results/qwen/qwen.jsonl):
    results/qwen/qwen.jsonl               one record per complaint, with full telemetry
    results/qwen/qwen_run.json            run summary + config + prompt hash
    results/qwen/qwen_system_prompt.txt   the exact system prompt used
"""
import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv

from src.benchmark import summarise
from src.prompt import build_system_prompt
from src.qwen_llm import QwenLLM
from src.schema import build_schema
from src.taxonomy import load_taxonomy
from src.triage import triage_one


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/llm.yaml")
    p.add_argument("--data", default="data/complaints_500.csv")
    p.add_argument("--ids", help="CSV with a complaint_id column; triage only those")
    p.add_argument("--out", default="results/qwen/qwen.jsonl")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4, help="parallel requests to vLLM")
    p.add_argument("--no-rules", action="store_true", help="prompt without decision rules")
    a = p.parse_args()

    load_dotenv()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    tax = load_taxonomy()
    schema = build_schema(tax)
    system_prompt = build_system_prompt(tax, use_decision_rules=not a.no_rules)
    prompt_hash = hashlib.sha256(system_prompt.encode()).hexdigest()[:12]
    json_schema = schema.model_json_schema() if cfg["llm"]["use_json_schema"] else None
    llm = QwenLLM.from_config(cfg, log_file="logs/triage.log")
    system_prompt_tokens = llm.count_tokens(text=system_prompt)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stem = out.with_suffix("")
    Path(f"{stem}_system_prompt.txt").write_text(system_prompt, encoding="utf-8")

    df = pd.read_csv(a.data, dtype=str)
    if a.ids:
        df = df[df["complaint_id"].isin(pd.read_csv(a.ids, dtype=str)["complaint_id"])]
    done = set()
    if out.exists():
        done = {json.loads(line)["complaint_id"] for line in out.open(encoding="utf-8")}
    todo = df[~df["complaint_id"].isin(done)]
    if a.limit:
        todo = todo.head(a.limit)
    print(f"{len(done)} already done, {len(todo)} to triage | model {cfg['llm']['model']} | "
          f"prompt {prompt_hash} ({system_prompt_tokens} tokens) | workers {a.workers}")

    lock, t0 = threading.Lock(), time.time()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def work(row):
        res = triage_one(llm, schema, system_prompt, row.narrative, row.tags, cfg, json_schema,
                         system_prompt_tokens=system_prompt_tokens)
        return {"complaint_id": row.complaint_id, "model": cfg["llm"]["model"],
                "prompt_hash": prompt_hash, "decision_rules": not a.no_rules,
                "thinking": cfg["llm"]["thinking"], "json_schema": json_schema is not None, **res}

    with ThreadPoolExecutor(a.workers) as pool, out.open("a", encoding="utf-8") as f:
        futures = [pool.submit(work, row) for row in todo.itertuples()]
        for i, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if i % 25 == 0 or i == len(futures):
                el = time.time() - t0
                print(f"  {i}/{len(futures)} done ({el:.0f}s, {i / el * 60:.1f}/min)")
    wall = time.time() - t0

    res = pd.read_json(out, lines=True, dtype={"complaint_id": str})
    summary = {
        "run": {"started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "this_session_complaints": len(todo), "this_session_wall_s": round(wall, 1),
                "data": a.data, "ids": a.ids, "out": str(out)},
        "config": {**cfg, "decision_rules": not a.no_rules, "prompt_hash": prompt_hash,
                   "system_prompt_tokens": system_prompt_tokens},
        "metrics": summarise(res, wall_time_s=wall if len(todo) == len(res) else None, workers=a.workers),
    }
    Path(f"{stem}_run.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    m = summary["metrics"]
    print(f"\nrecords {m['complaints']} | status {m['status']} | first-try valid {m['first_try_valid_rate']:.1%}"
          f" | repair retries {m['repair_retry_rate']:.1%} | errors {m['error_kinds']}")
    lat, tok = m["latency_s"]["llm_per_complaint"], m["tokens"]
    print(f"LLM latency per complaint: p50 {lat['p50']}s  p95 {lat['p95']}s  max {lat['max']}s")
    print(f"tokens per complaint: in {tok['tokens_in']['mean']}  out {tok['tokens_out']['mean']}"
          f"  (system prompt {system_prompt_tokens}, complaint p50 "
          f"{(tok.get('complaint_tokens') or {}).get('p50')})")
    print(f"guards changed {m['overridden_by_guards']} records | requires_human {m['requires_human_rate']:.0%}")
    print(f"summary -> {stem}_run.json")


if __name__ == "__main__":
    main()