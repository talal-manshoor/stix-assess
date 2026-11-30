"""Pydantic schema for one triage record. The category enum comes from the taxonomy,
so a hallucinated category fails validation instead of reaching the output.

Field order matters: with guided decoding the model writes fields in this order, so the
reasons come first and the decisions are made after the model has written its reasoning."""
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.taxonomy import category_names

REASON = dict(min_length=5, max_length=300)
BRIEF_FIELDS = ["category", "urgency", "summary", "requires_human", "confidence_note"]


def build_schema(tax):
    Category = Enum("Category", {c: c for c in category_names(tax)}, type=str)

    class TriageRecord(BaseModel):
        model_config = ConfigDict(extra="forbid", use_enum_values=True)
        reason_category: str = Field(**REASON)
        reason_urgency: str = Field(**REASON)
        reason_requires_human: str = Field(**REASON)
        category: Category
        urgency: Literal["low", "medium", "high"]
        summary: str = Field(min_length=10, max_length=400)
        requires_human: bool
        confidence_note: str = Field(min_length=5, max_length=400)

    return TriageRecord