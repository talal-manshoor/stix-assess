"""Run-level performance summary from a triage results file (one JSON line per complaint)."""
import pandas as pd


def pct(s, q):
    s = s.dropna()
    return round(float(s.quantile(q)), 3) if len(s) else None


def describe(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    if not len(s):
        return None
    return {"mean": round(float(s.mean()), 2), "p50": pct(s, .5), "p90": pct(s, .9),
            "p95": pct(s, .95), "p99": pct(s, .99), "max": round(float(s.max()), 2),
            "total": round(float(s.sum()), 2)}


def summarise(res, wall_time_s=None, workers=None):
    """res: DataFrame of results. Returns a JSON-serialisable dict."""
    n = len(res)
    errors = res["errors"].explode().dropna().value_counts().to_dict()
    reasons = res["override_reasons"].explode().dropna()
    reasons = reasons.str.split(":").str[0].value_counts().to_dict()
    out = {
        "complaints": n,
        "status": res["status"].value_counts().to_dict(),
        "first_try_valid_rate": round(float(res["first_try_valid"].mean()), 4),
        "repair_retry_rate": round(float((res["attempts"] > 1).mean()), 4),
        "fallback_rate": round(float((res["status"] == "fallback").mean()), 4),
        "attempts": res["attempts"].value_counts().sort_index().to_dict(),
        "error_kinds": errors,
        "api_errors": res["api_errors"].explode().dropna().value_counts().to_dict(),
        "hit_max_tokens": int(res["hit_max_tokens"].sum()),
        "truncated_inputs": int(res["truncated"].sum()),
        "overridden_by_guards": int(res["overridden"].sum()),
        "override_reasons": reasons,
        "latency_s": {"wall_per_complaint": describe(res["wall_latency_s"]),
                      "llm_per_complaint": describe(res["llm_latency_s"])},
        "tokens": {k: describe(res[k]) for k in (
            "tokens_in", "tokens_out", "tokens_total", "system_prompt_tokens",
            "complaint_tokens", "chat_template_tokens", "repair_tokens_in", "repair_tokens_out")
            if k in res},
        "category_counts": res["category"].value_counts().to_dict(),
        "urgency_counts": res["urgency"].value_counts().to_dict(),
        "requires_human_rate": round(float(res["requires_human"].mean()), 4),
    }
    first = pd.json_normalize(res["attempt_log"].str[0])
    if "output_tokens_per_s" in first:
        out["output_tokens_per_s_first_attempt"] = describe(first["output_tokens_per_s"])
    if wall_time_s:
        out["run_wall_time_s"] = round(wall_time_s, 1)
        out["throughput_complaints_per_min"] = round(n / wall_time_s * 60, 2)
        out["workers"] = workers
    return out