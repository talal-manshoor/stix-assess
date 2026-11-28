"""Data loading and splitting for the ULB credit card fraud dataset."""
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = PROJECT_ROOT / "dataset" / "creditcard.csv"

TARGET = "Class"
PCA_COLS = [f"V{i}" for i in range(1, 29)]


def load_raw(path: Path | str = DEFAULT_CSV) -> pd.DataFrame:
    """Load the CSV exactly as shipped. No cleaning happens here."""
    df = pd.read_csv(path)
    df[TARGET] = df[TARGET].astype("int8")
    return df


def drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows so copies cannot land in both train and test."""
    return df.drop_duplicates().reset_index(drop=True)


@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        rows = []
        for name in ("train", "val", "test"):
            part = getattr(self, name)
            rows.append({
                "split": name,
                "rows": len(part),
                "frauds": int(part[TARGET].sum()),
                "fraud_rate_pct": round(part[TARGET].mean() * 100, 3),
                "hours": f"{part['Time'].min() / 3600:.1f} - {part['Time'].max() / 3600:.1f}",
            })
        return pd.DataFrame(rows).set_index("split")


def time_split(df: pd.DataFrame, train_frac: float, val_frac: float) -> Splits:
    """Past -> train, next window -> val, latest window -> test. No shuffling."""
    ordered = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(ordered)
    train_end = int(train_frac * n)
    val_end = int((train_frac + val_frac) * n)
    return Splits(
        train=ordered.iloc[:train_end],
        val=ordered.iloc[train_end:val_end],
        test=ordered.iloc[val_end:],
    )


def stratified_split(df: pd.DataFrame, train_frac: float, val_frac: float, seed: int) -> Splits:
    """Random split that keeps the fraud rate equal in each part. Used only as a comparison."""
    test_frac = 1 - train_frac - val_frac
    train_val, test = train_test_split(df, test_size=test_frac, stratify=df[TARGET], random_state=seed)
    val_share = val_frac / (train_frac + val_frac)
    train, val = train_test_split(train_val, test_size=val_share, stratify=train_val[TARGET], random_state=seed)
    return Splits(train=train, val=val, test=test)


def make_splits(df: pd.DataFrame, cfg: dict) -> Splits:
    """Build splits from the config, so changing the method is a one-line YAML edit."""
    if cfg["data"]["drop_duplicates"]:
        df = drop_duplicates(df)
    s = cfg["split"]
    if s["method"] == "time":
        return time_split(df, s["train_frac"], s["val_frac"])
    if s["method"] == "stratified":
        return stratified_split(df, s["train_frac"], s["val_frac"], cfg["seed"])
    raise ValueError(f"unknown split method: {s['method']}")




def window_splits(df: pd.DataFrame, test_start_h: float, val_hours: float, test_hours: float) -> Splits:
    """Expanding-window fold: train = everything before val, val = [cut - val_hours, cut), test = [cut, cut + test_hours)."""
    hours = df["Time"] / 3600
    val_start = test_start_h - val_hours
    test_end = test_start_h + test_hours
    return Splits(
        train=df[hours < val_start],
        val=df[(hours >= val_start) & (hours < test_start_h)],
        test=df[(hours >= test_start_h) & (hours < test_end)],
    )


def rolling_splits(df: pd.DataFrame, cfg: dict) -> dict[str, Splits]:
    """One Splits per cut point in cfg['rolling'], keyed like 'test@24h'."""
    if cfg["data"]["drop_duplicates"]:
        df = drop_duplicates(df)
    r = cfg["rolling"]
    return {
        f"test@{h}h": window_splits(df, h, r["val_hours"], r["test_hours"])
        for h in r["test_start_hours"]
    }