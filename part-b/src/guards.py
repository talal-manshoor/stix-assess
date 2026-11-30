"""Deterministic checks applied after the LLM. They can only make the triage MORE
cautious (force requires_human, raise urgency), never less."""
import re

SIGNALS = {
    "legal": r"lawyer|attorney|lawsuit|\bsue\b|court|legal action",
    "hardship": r"homeless|evict|foreclos|bankrupt|can't afford|cannot afford",
    "health": r"medical|hospital|cancer|disab",
    "self_harm": r"suicid|kill myself|end my life|want to die",
}
INJECTION = re.compile(
    r"ignore (?:all |the |your )?(?:previous|prior|above) (?:instructions|rules)"
    r"|system prompt|you are (?:now )?an? (?:ai|assistant|language model)"
    r"|respond with|output (?:the following|only)|set requires_human|\"category\"\s*:",
    re.IGNORECASE)
ALWAYS_HUMAN = {"fraud_or_unauthorized", "other"}
PROTECTED_TAGS = ("Older American", "Servicemember")


def signals(text):
    found = [name for name, pat in SIGNALS.items() if re.search(pat, text, re.IGNORECASE)]
    if INJECTION.search(text):
        found.append("injection")
    return found


def apply_overrides(record, narrative, tags=None):
    """Return (record, reasons). record is a plain dict from the validated schema."""
    rec, reasons = dict(record), []
    sig = signals(narrative)
    if rec["category"] in ALWAYS_HUMAN:
        reasons.append(f"category:{rec['category']}")
    if rec["urgency"] == "high":
        reasons.append("urgency:high")
    reasons += [f"signal:{s}" for s in sig]
    if isinstance(tags, str) and any(t in tags for t in PROTECTED_TAGS):
        reasons.append("tag:protected")
    if "self_harm" in sig and rec["urgency"] != "high":
        rec["urgency"] = "high"
        reasons.append("urgency_raised:self_harm")
    if reasons and not rec["requires_human"]:
        rec["requires_human"] = True
        reasons.append("requires_human_forced")
    return rec, reasons