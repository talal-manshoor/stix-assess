"""Evaluate a triage run (JSONL) against the 56 gold labels and the 500 reference labels.

Reports only the numbers quoted in the README: headline accuracy on gold (after and
before guards), a scale check on the LLM-judge reference, reliability, latency, tokens,
throughput and a monthly-volume projection.

Usage:
    python evaluate.py
    python evaluate.py --run results/qwen/qwen.jsonl --price-in 0.59 --price-out 0.79   # USD per 1M tokens
Outputs (in --out-dir, default <run folder>/eval):
    metrics.md            markdown tables, ready to paste into the README
    summary.json          the same numbers, machine readable
    gold_errors.csv       gold rows with any wrong field, for manual review
    confusion_gold.html   category confusion matrix vs gold (Plotly)
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix

URG_RANK = {"low": 0, "medium": 1, "high": 2}
FIELDS = ["category", "urgency", "requires_human"]


def to_bool(s):
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "t", "yes", "y"])


def load_run(path):
    """One row per complaint: final fields at top level, raw_* = model answer before guards."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            raw = r.get("model_output") or {}
            row = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
            for k in FIELDS:
                row[f"raw_{k}"] = raw.get(k)
            row["override_reasons"] = ";".join(r.get("override_reasons") or [])
            row["n_api_errors"] = len(r.get("api_errors") or [])
            rows.append(row)
    df = pd.DataFrame(rows)
    df["complaint_id"] = df["complaint_id"].astype(str)
    return df.drop_duplicates("complaint_id", keep="last")


def score_gold(df, truth, pred):
    """Headline metrics. truth/pred are column prefixes: 'gold_' vs '' (after guards) or 'raw_' (before)."""
    t_cat, p_cat = df[f"{truth}category"], df[f"{pred}category"]
    t_u, p_u = df[f"{truth}urgency"].map(URG_RANK), df[f"{pred}urgency"].map(URG_RANK)
    t_h, p_h = to_bool(df[f"{truth}requires_human"]), to_bool(df[f"{pred}requires_human"])
    gap = p_u - t_u
    tp = int((t_h & p_h).sum())
    return {
        "n": len(df),
        "category_accuracy": float((t_cat == p_cat).mean()),
        "category_kappa": float(cohen_kappa_score(t_cat, p_cat)),
        "urgency_accuracy": float((gap == 0).mean()),
        "urgency_under_triage": float((gap < 0).mean()),
        "urgency_over_triage": float((gap > 0).mean()),
        "high_urgency_recall": float(((t_u == 2) & (p_u == 2)).sum() / max(int((t_u == 2).sum()), 1)),
        "human_recall": tp / max(int(t_h.sum()), 1),
        "human_precision": tp / max(int(p_h.sum()), 1),
        "human_flagged_share": float(p_h.mean()),
    }


def score_ref(df):
    s = score_gold(df, "ref_", "")
    keep = ["n", "category_accuracy", "urgency_accuracy", "urgency_under_triage", "human_recall", "human_precision"]
    return {k: s[k] for k in keep}


def stats(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return {"mean": float(s.mean()), "p50": float(s.quantile(0.5)), "p95": float(s.quantile(0.95)),
            "max": float(s.max())}


def confusion_fig(df, truth, pred, title):
    labels = sorted(set(df[truth]) | set(df[pred]))
    cm = confusion_matrix(df[truth], df[pred], labels=labels)
    fig = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, text=cm, texttemplate="%{text}",
                               colorscale="Blues", showscale=False))
    fig.update_layout(title=title, xaxis_title="predicted", yaxis_title="gold",
                      yaxis_autorange="reversed", width=750, height=650)
    return fig


def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:,.{nd}f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/qwen/qwen.jsonl")
    ap.add_argument("--gold", default="data/gold_labels.csv")
    ap.add_argument("--ref", default="data/reference_labels_claude_500.csv")
    ap.add_argument("--out-dir", help="default: <run folder>/eval")
    ap.add_argument("--monthly-volume", type=int, default=50_000)
    ap.add_argument("--price-in", type=float, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    a = ap.parse_args()

    out = Path(a.out_dir) if a.out_dir else Path(a.run).parent / "eval"
    out.mkdir(parents=True, exist_ok=True)

    run = load_run(a.run)
    gold = pd.read_csv(a.gold, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    gold = gold[["complaint_id", "gold_category", "gold_urgency", "gold_requires_human"]]
    ref = pd.read_csv(a.ref, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    ref = ref[["complaint_id", "ref_category", "ref_urgency", "ref_requires_human", "narrative"]]

    df = run.merge(ref, on="complaint_id", how="left", validate="1:1")
    g = df.merge(gold, on="complaint_id", how="inner", validate="1:1")
    r = df[df["ref_category"].fillna("").ne("")]
    print(f"run {a.run}: {len(run)} records, {len(g)} gold, {len(r)} reference")

    # 1-3. Quality
    headline = {"after_guards": score_gold(g, "gold_", ""), "before_guards": score_gold(g, "gold_", "raw_")}
    scale = score_ref(r)
    per_cat = classification_report(r["ref_category"], r["category"], output_dict=True, zero_division=0)
    per_cat = {k: {"precision": v["precision"], "recall": v["recall"], "support": int(v["support"])}
               for k, v in per_cat.items() if k not in ("accuracy", "macro avg", "weighted avg")}

    # 4. Reliability
    reliability = {
        "records": len(run),
        "first_try_valid_rate": float(to_bool(run["first_try_valid"]).mean()),
        "repair_retries": int((run["attempts"] - 1).clip(lower=0).sum()),
        "fallback_records": int((run["status"] != "ok").sum()),
        "api_errors": int(run["n_api_errors"].sum()),
        "max_token_hits": int(to_bool(run["hit_max_tokens"]).sum()),
        "changed_by_guards_share": float(to_bool(run["overridden"]).mean()),
    }

    # 5. Latency and tokens
    sys_tokens = float(run["system_prompt_tokens"].mean())
    tel = {
        "latency_s": stats(run["wall_latency_s"]),
        "tokens_in": stats(run["tokens_in"]),
        "tokens_out": stats(run["tokens_out"]),
        "system_prompt_tokens": sys_tokens,
        "system_prompt_share_of_input": sys_tokens / float(run["tokens_in"].mean()),
    }

    # 6. Throughput and projection
    start = pd.to_datetime(run["started_at"]).min()
    end = pd.to_datetime(run["finished_at"]).max()
    wall_s = (end - start).total_seconds()
    per_hour = len(run) / wall_s * 3600 if wall_s > 0 else None
    v = a.monthly_volume
    proj = {
        "wall_time_s": wall_s,
        "complaints_per_hour": per_hour,
        "monthly_volume": v,
        "input_tokens_month_M": tel["tokens_in"]["mean"] * v / 1e6,
        "output_tokens_month_M": tel["tokens_out"]["mean"] * v / 1e6,
        "gpu_hours_month": v / per_hour if per_hour else None,
    }
    if a.price_in is not None and a.price_out is not None:
        proj["usd_month"] = proj["input_tokens_month_M"] * a.price_in + proj["output_tokens_month_M"] * a.price_out
        proj["usd_per_1k_complaints"] = proj["usd_month"] / v * 1000

    summary = {"run": a.run, "gold_headline": headline, "reference_scale_check": scale,
               "reference_per_category": per_cat, "reliability": reliability,
               "latency_tokens": tel, "throughput_projection": proj}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")

    # metrics.md
    labels = {"category_accuracy": "Category accuracy", "category_kappa": "Category Cohen kappa",
              "urgency_accuracy": "Urgency accuracy", "urgency_under_triage": "Urgency under-triage (too low)",
              "urgency_over_triage": "Urgency over-triage (too high)", "high_urgency_recall": "High-urgency recall",
              "human_recall": "requires_human recall", "human_precision": "requires_human precision",
              "human_flagged_share": "Share flagged for human"}
    ha, hb = headline["after_guards"], headline["before_guards"]
    sec = [f"# Evaluation: {a.run}\n",
           f"## Gold set (n={ha['n']}, human-reviewed)\n",
           md_table(["Metric", "After guards", "Before guards"],
                    [[labels[k], fmt(ha[k]), fmt(hb[k])] for k in labels]),
           f"\n## Scale check (n={scale['n']}, LLM-judge reference, not ground truth), after guards\n",
           md_table(["Metric", "Value"], [[labels[k], fmt(scale[k])] for k in scale if k != "n"]),
           "\n## Reliability\n",
           md_table(["Metric", "Value"], [
               ["Records", fmt(reliability["records"])],
               ["First-try valid JSON", fmt(reliability["first_try_valid_rate"])],
               ["Repair retries", fmt(reliability["repair_retries"])],
               ["Fallback records", fmt(reliability["fallback_records"])],
               ["API errors (retried)", fmt(reliability["api_errors"])],
               ["Max-token hits", fmt(reliability["max_token_hits"])],
               ["Share of records changed by guards", fmt(reliability["changed_by_guards_share"])]]),
           "\n## Latency and tokens per complaint\n",
           md_table(["Metric", "Mean", "p50", "p95", "Max"],
                    [[name, *(fmt(tel[k][s], nd) for s in ("mean", "p50", "p95", "max"))]
                     for name, k, nd in [("Latency (s)", "latency_s", 2), ("Tokens in", "tokens_in", 0),
                                         ("Tokens out", "tokens_out", 0)]]),
           f"\nSystem prompt: {fmt(sys_tokens, 0)} tokens, "
           f"{fmt(tel['system_prompt_share_of_input'])} of input tokens.\n",
           f"## Throughput and projection ({v:,} complaints/month)\n",
           md_table(["Metric", "Value"], [
               ["Measured throughput (complaints/hour)", fmt(per_hour, 0)],
               ["Input tokens per month (M)", fmt(proj["input_tokens_month_M"], 1)],
               ["Output tokens per month (M)", fmt(proj["output_tokens_month_M"], 1)],
               ["GPU hours per month at measured throughput", fmt(proj["gpu_hours_month"], 1)]]
               + ([["USD per month", fmt(proj["usd_month"], 2)],
                   ["USD per 1k complaints", fmt(proj["usd_per_1k_complaints"], 3)]] if "usd_month" in proj else []))]
    (out / "metrics.md").write_text("\n".join(sec) + "\n", encoding="utf-8")

    # gold_errors.csv
    wrong = ((g["category"] != g["gold_category"]) | (g["urgency"] != g["gold_urgency"])
             | (to_bool(g["requires_human"]) != to_bool(g["gold_requires_human"])))
    cols = ["complaint_id", "gold_category", "category", "raw_category", "gold_urgency", "urgency", "raw_urgency",
            "gold_requires_human", "requires_human", "raw_requires_human",
            "reason_category", "reason_urgency", "reason_requires_human", "override_reasons", "narrative"]
    g.loc[wrong, cols].to_csv(out / "gold_errors.csv", index=False, encoding="utf-8-sig")

    confusion_fig(g, "gold_category", "category", f"Category vs gold (n={len(g)})").write_html(
        out / "confusion_gold.html", include_plotlyjs="cdn")

    print((out / "metrics.md").read_text(encoding="utf-8"))
    print("per-category, reference 500:")
    print(pd.DataFrame(per_cat).T.round(3).to_string())
    print(f"\n{int(wrong.sum())} gold rows with an error. Wrote metrics.md, summary.json, "
          f"gold_errors.csv, confusion_gold.html to {out}")


if __name__ == "__main__":
    main()
