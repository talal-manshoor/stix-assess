"""End-to-end Part A pipeline in one command.

    python -m src.train                                  # default config, all models
    python -m src.train --models logreg lightgbm         # subset
    python -m src.train --config configs/other.yaml      # different assumptions

Steps: load -> dedupe -> time split -> features -> fit on train -> threshold on val
-> score test once -> write reports/run/{results.csv, results.json, alerts_<model>.csv}.
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.config import DEFAULT_CONFIG, load_config
from src.data import PROJECT_ROOT, load_raw, make_splits
from src.evaluate import alert_budget, evaluate, threshold_for_max_savings
from src.explain import reason_codes
from src.features import build_features
from src.models import MODELS, build_model

EXPLAINABLE = {"logreg", "lightgbm"}


def run(cfg: dict, model_names: list[str], out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = cfg["evaluation"]

    splits = make_splits(load_raw(PROJECT_ROOT / cfg["data"]["csv"]), cfg)
    print(splits.summary().to_string(), "\n")
    X_tr, y_tr = build_features(splits.train, cfg)
    X_va, y_va = build_features(splits.val, cfg)
    X_te, y_te = build_features(splits.test, cfg)
    val_budget = alert_budget(splits.val["Time"], ev["alerts_per_day"])

    rows = []
    for name in model_names:
        t0 = time.perf_counter()
        model = build_model(name, cfg).fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0

        thr = threshold_for_max_savings(y_va, model.score(X_va), splits.val["Amount"],
                                        ev["review_cost"], max_alerts=val_budget)
        s_te = model.score(X_te)
        row = evaluate(name, y_te, s_te, splits.test["Amount"], splits.test["Time"], cfg, thr)
        row["fit_seconds"] = fit_s
        rows.append(row)
        print(f"{name:17s} PR-AUC {row['pr_auc']:.3f}  recall@budget {row['recall_at_budget']:.3f}  "
              f"alerts {row['thr_alerts']}  net savings {row['thr_net_savings']:,.0f}")

        if name in EXPLAINABLE:
            flagged = X_te[s_te >= thr]
            alerts = pd.DataFrame({
                "score": s_te[s_te >= thr],
                "amount": splits.test.loc[flagged.index, "Amount"].values,
                "is_fraud": y_te[flagged.index].values,
            }, index=flagged.index).join(reason_codes(model, flagged)).sort_values("score", ascending=False)
            alerts.to_csv(out_dir / f"alerts_{name}.csv")

    results = pd.DataFrame(rows).set_index("model")
    results.to_csv(out_dir / "results.csv")
    with open(out_dir / "results.json", "w") as f:
        json.dump({"config": cfg, "results": results.reset_index().to_dict(orient="records")}, f, indent=2, default=str)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the PayGuard fraud models.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "run"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    run(cfg, args.models, Path(args.out))
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()