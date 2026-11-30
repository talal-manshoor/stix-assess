"""Triage one complaint: prompt -> Qwen -> parse -> validate (repair retries) -> guards.

Never raises and never drops a complaint: if every attempt fails, a safe fallback
record is returned (category other, requires_human true) with the failure recorded.
Every attempt's telemetry is kept, so cost, latency and failure stats can be computed later.
"""
import time
from datetime import datetime, timezone

from pydantic import ValidationError

from src.guards import apply_overrides, signals
from src.prompt import build_user_message
from src.qwen_llm import parse_json_output


def error_kind(exc):
    if isinstance(exc, ValidationError):
        fields = {str(e["loc"][0]) for e in exc.errors() if e["loc"]}
        return "invalid_category" if "category" in fields else "schema_violation"
    return "no_json"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def triage_one(llm, schema, system_prompt, narrative, tags, cfg, json_schema=None,
               system_prompt_tokens=None):
    t = cfg["triage"]
    user_msg, input_info = build_user_message(narrative, t["max_words"], return_info=True)
    messages = [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg}]

    complaint_tokens = llm.count_tokens(text=user_msg)
    first_prompt_tokens = llm.count_tokens(messages=messages)
    template_tokens = (first_prompt_tokens - system_prompt_tokens - complaint_tokens
                       if None not in (first_prompt_tokens, system_prompt_tokens, complaint_tokens) else None)

    meta = {"started_at": now(), "attempts": 0, "errors": [], "api_errors": [],
            "attempt_log": [], "status": "ok", **input_info,
            "system_prompt_tokens": system_prompt_tokens, "complaint_tokens": complaint_tokens,
            "chat_template_tokens": template_tokens, "first_prompt_tokens": first_prompt_tokens,
            "input_signals": signals(narrative)}
    tic = time.time()
    record = None

    for n in range(1, t["max_attempts"] + 1):
        meta["attempts"] = n
        try:
            out = llm.chat(messages, json_schema=json_schema)
        except Exception as e:  # transport failure after the client's own retries
            meta["errors"].append(f"api:{type(e).__name__}")
            meta["attempt_log"].append({"attempt": n, "error": f"api:{type(e).__name__}: {str(e)[:200]}"})
            break
        meta["api_errors"] += out["api_errors"]
        entry = {"attempt": n, **{k: out[k] for k in (
            "latency_s", "retry_wait_s", "tokens_in", "tokens_out", "tokens_total",
            "output_tokens_per_s", "finish_reason", "hit_max_tokens",
            "raw_chars", "thinking_chars", "answer_chars")}, "raw_output": out["text"]}
        try:
            record = schema.model_validate(parse_json_output(out["text"])).model_dump()
            entry["error"] = None
            meta["attempt_log"].append(entry)
            break
        except (ValueError, ValidationError) as e:
            kind = error_kind(e)
            meta["errors"].append(kind)
            entry["error"] = f"{kind}: {str(e)[:300]}"
            meta["attempt_log"].append(entry)
            messages += [
                {"role": "assistant", "content": out["text"]},
                {"role": "user", "content": f"That reply was invalid: {str(e)[:500]}\n"
                                            "Reply with only the corrected JSON object."}]

    # Totals across attempts (what you would actually pay for).
    log = [a for a in meta["attempt_log"] if "latency_s" in a]
    meta.update(
        finished_at=now(),
        wall_latency_s=round(time.time() - tic, 3),
        llm_latency_s=round(sum(a["latency_s"] for a in log), 3),
        tokens_in=sum(a["tokens_in"] or 0 for a in log),
        tokens_out=sum(a["tokens_out"] or 0 for a in log),
        repair_tokens_in=sum(a["tokens_in"] or 0 for a in log[1:]),
        repair_tokens_out=sum(a["tokens_out"] or 0 for a in log[1:]),
        hit_max_tokens=any(a["hit_max_tokens"] for a in log),
        first_try_valid=bool(log) and log[0].get("error") is None,
    )
    meta["tokens_total"] = meta["tokens_in"] + meta["tokens_out"]

    if record is not None:
        model_record = dict(record)
        record, reasons = apply_overrides(record, narrative, tags)
        return {**record, "model_output": model_record, "override_reasons": reasons,
                "overridden": record != model_record, **meta}

    meta["status"] = "fallback"
    return {"category": "other", "urgency": "medium",
            "summary": "Automatic triage failed; needs manual review.",
            "requires_human": True,
            "confidence_note": f"Fallback after {meta['attempts']} attempts: {meta['errors']}",
            "model_output": None, "override_reasons": ["fallback"], "overridden": True, **meta}