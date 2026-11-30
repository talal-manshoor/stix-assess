# Stix

Three parts for PayGuard:

| Part | What it is | Folder |
|---|---|---|
| A | Fraud detection prototype on historical card data | [`part-a/`](part-a/) |
| B | LLM complaint triage: category, urgency, summary, human-review flag | [`part-b/`](part-b/) |
| C | Design memo: taking Part B to production | [`memo/memo.pdf`](memo/memo.pdf) |

Approach throughout: evaluate honestly (time-aware splits, confidence intervals, human-reviewed gold labels) and design for safety (guards, human in the loop).

Video walkthrough (5 min): **[Watch on G drive](https://drive.google.com/file/d/1fSPFpMx7nvV2jpkdHtUqUbWDgsfIKYAe/view?usp=sharing)**
AI usage: [`AI_USAGE.md`](AI_USAGE.md)

---

## Setup

Each part has its own virtual environment and `requirements.txt`. Python 3.11.

### Part A
```bash
cd part-a
python -m venv .venv
source .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into `part-a/dataset/`, then:
```bash
python -m src.train                # about 70 s, writes reports/run/
```

### Part B
```bash
cd part-b
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
python evaluate.py                 # offline: scores the committed Qwen outputs
```
To re-run the model itself, `run_triage.py` needs an OpenAI-compatible vLLM endpoint serving Qwen. Set it in `configs/llm.yaml`. The data (`data/complaints_500.csv`) and the labels are committed. `scripts/` shows how the sample was built from public CFPB complaints.

---

## Results

### Part A: is ML fraud detection viable? Yes.
Tested once on the last 7.7 hours of data, unseen during training (74 frauds):

| Model | PR-AUC (95% CI) | Alerts | Real fraud | Net savings |
|---|---|---|---|---|
| Rule (V14) | 0.64 (0.54-0.74) | 90 | 56% | 3,112 |
| Logistic regression | 0.74 (0.64-0.85) | 55 | 93% | 4,447 |
| **LightGBM** | **0.80 (0.71-0.88)** | 63 | 89% | **4,774** |

LightGBM is recommended. Every alert comes with a reason, and scoring takes microseconds. Calibration and XGBoost experiments live on the `part-a/calibration` and `part-a/xgboost` branches.

### Part B: triage on 56 human-reviewed gold labels
| Metric | Value |
|---|---|
| Category accuracy / Cohen's kappa | 0.714 / 0.655 |
| Urgency accuracy | 0.786 |
| Urgency under-triage (too low) | 0.071 |
| requires_human recall, model only / with guards | 0.885 / **0.962** |
| requires_human precision | 0.543 |
| Valid structured output | 100% |

Recall comes first: missing a fraud, legal or hardship case costs far more than an extra review, so over-flagging is a deliberate trade-off. A scale check on 500 LLM-judge labels shows the same pattern (category 0.68, human recall 0.94). It is a consistency check only, not a headline number.

### Part C
The memo covers the architecture (in-country, PII masked before the model, the LLM suggests and a human decides), monitoring for silent failures, data residency and retention, a phased rollout with a human-in-the-loop stage, and the infrastructure PayGuard needs to provide.

---

## What I cut and why
- **Part A:** no real-time serving API and no hyperparameter search. With 74 test frauds, tuning gains would sit inside the confidence interval, so evaluation rigour mattered more.
- **Part B:** no fine-tuning, and only one production model was benchmarked in depth. The gold set is 56 rows. Labelling more would make the numbers more trustworthy and is the first thing I'd do next.
- **Both:** no Docker or CI. Two venvs, tested from a clean clone, were enough for the scope.

## Repository layout
```
part-a/      configs, src, notebooks (01-05), requirements.txt, README
part-b/      configs, src, scripts, data, results, notebooks, README
memo/        memo.pdf, architecture.png
AI_USAGE.md
```
