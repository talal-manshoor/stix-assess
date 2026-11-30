"""Client for a Qwen model served by vLLM through its OpenAI-compatible API.

Responsibilities: one call to the model (with retries on transport errors), exact
token counting via vLLM's /tokenize endpoint, and turning raw text into a JSON
object (strip <think>, code fences, extra text). Schema validation is in triage.py.
"""
import json
import os
import re
import time

import openai
import requests
from openai import OpenAI

from src.logger import Logger

RETRYABLE = (openai.APITimeoutError, openai.APIConnectionError,
             openai.RateLimitError, openai.InternalServerError)


def extract_last_json_object(text):
    """Return the last complete JSON object in text, or None. Uses the JSON
    parser itself (raw_decode) rather than counting braces."""
    decoder = json.JSONDecoder()
    found, i = None, text.find("{")
    while i != -1:
        try:
            obj, end = decoder.raw_decode(text, i)
            if isinstance(obj, dict):
                found = obj
            i = text.find("{", end)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
    return found


def split_thinking(raw):
    """Return (thinking_text, answer_text). Qwen3 puts reasoning in <think>...</think>."""
    parts = re.split(r"</think>", raw, flags=re.IGNORECASE)
    if len(parts) == 1:
        return "", raw.strip()
    thinking = re.sub(r"<think>", "", "</think>".join(parts[:-1]), flags=re.IGNORECASE)
    return thinking.strip(), parts[-1].strip()


def parse_json_output(raw):
    """Raw model text -> dict. Raises ValueError if no JSON object is found."""
    _, text = split_thinking(raw)
    for block in reversed(re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)):
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    obj = extract_last_json_object(text)
    if obj is None:
        raise ValueError(f"no JSON object in model output: {text[:200]!r}")
    return obj


class QwenLLM(Logger):
    def __init__(self, base_url, model, timeout_s=300, temperature=0.0, max_tokens=512,
                 thinking=False, api_retries=3, api_key_env="QWEN_API_KEY", log_file=None):
        super().__init__("QwenLLM", log_file=log_file)
        self.base_url = base_url.rstrip("/")
        self.server_root = re.sub(r"/v1$", "", self.base_url)   # /tokenize lives at the root
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.api_retries = api_retries
        self.timeout_s = timeout_s
        self.client = OpenAI(base_url=self.base_url, api_key=os.getenv(api_key_env, "not-needed"),
                             timeout=timeout_s, max_retries=0)  # we retry ourselves, with logging
        self._tokenize_ok = True

    @classmethod
    def from_config(cls, cfg, log_file=None):
        c = cfg["llm"]
        base_url = os.getenv(c.get("base_url_env", "QWEN_BASE_URL")) or c["base_url"]
        return cls(base_url, c["model"], c["timeout_s"], c["temperature"], c["max_tokens"],
                   c["thinking"], c["api_retries"], c.get("api_key_env", "QWEN_API_KEY"), log_file)

    def settings(self):
        return {"base_url": self.base_url, "model": self.model, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "thinking": self.thinking}

    def count_tokens(self, text=None, messages=None):
        """Exact token count from vLLM's /tokenize (same tokenizer as the model).
        messages=... includes the chat template. Returns None if the endpoint is unavailable."""
        if not self._tokenize_ok:
            return None
        body = {"model": self.model}
        if messages is not None:
            body.update(messages=messages, add_generation_prompt=True)
        else:
            body.update(prompt=text, add_special_tokens=False)
        try:
            r = requests.post(f"{self.server_root}/tokenize", json=body, timeout=30)
            r.raise_for_status()
            return r.json()["count"]
        except Exception as e:
            self.logger.warning("tokenize endpoint unavailable (%s); token breakdown disabled", e)
            self._tokenize_ok = False
            return None

    def chat(self, messages, json_schema=None):
        """One completion with transport retries. Returns a dict of text + telemetry.
        json_schema: if given, vLLM constrains decoding to that schema (guided decoding)."""
        extra_body = {"top_k": 1, "chat_template_kwargs": {"enable_thinking": self.thinking}}
        kwargs = {}
        if json_schema is not None:
            kwargs["response_format"] = {"type": "json_schema",
                                         "json_schema": {"name": "triage", "schema": json_schema}}
        api_errors, wait_s = [], 0.0
        for attempt in range(self.api_retries + 1):
            tic = time.time()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages, temperature=self.temperature,
                    max_tokens=self.max_tokens, extra_body=extra_body, **kwargs)
                latency = time.time() - tic
                usage = resp.usage
                raw = (resp.choices[0].message.content or "").strip()
                thinking, answer = split_thinking(raw)
                tokens_out = getattr(usage, "completion_tokens", None)
                return {
                    "text": raw,
                    "latency_s": round(latency, 3),
                    "retry_wait_s": round(wait_s, 3),
                    "tokens_in": getattr(usage, "prompt_tokens", None),
                    "tokens_out": tokens_out,
                    "tokens_total": getattr(usage, "total_tokens", None),
                    "output_tokens_per_s": round(tokens_out / latency, 1) if tokens_out and latency else None,
                    "finish_reason": resp.choices[0].finish_reason,
                    "hit_max_tokens": resp.choices[0].finish_reason == "length",
                    "raw_chars": len(raw),
                    "thinking_chars": len(thinking),
                    "answer_chars": len(answer),
                    "api_errors": api_errors,
                }
            except RETRYABLE as e:
                api_errors.append(type(e).__name__)
                if attempt == self.api_retries:
                    raise
                wait = 2 ** attempt
                self.logger.warning("%s on try %d, retrying in %ss", type(e).__name__, attempt + 1, wait)
                time.sleep(wait)
                wait_s += wait