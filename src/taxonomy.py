"""Triage taxonomy loaded from configs/taxonomy.yaml (single source of truth)."""
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAXONOMY = PROJECT_ROOT / "configs" / "taxonomy.yaml"


def load_taxonomy(path=DEFAULT_TAXONOMY):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def category_names(tax):
    return list(tax["categories"])


def issue_to_category(tax):
    """CFPB issue -> category, failing loudly if an issue is mapped twice."""
    mapping = {}
    for cat, spec in tax["categories"].items():
        for issue in spec.get("issues") or []:
            if issue in mapping:
                raise ValueError(f"issue {issue!r} mapped to {mapping[issue]} and {cat}")
            mapping[issue] = cat
    return mapping


def silver_labels(issues, tax):
    """Noisy reference label from the consumer-selected CFPB issue."""
    mapping = issue_to_category(tax)
    return issues.map(mapping).fillna(tax["fallback"])