# Part A: Fraud Detection Prototype

**Question from PayGuard:** is ML-based fraud detection viable on our historical card data?

**Answer:** yes. On the most recent, unseen 7.7 hours of data, a LightGBM model raised 63 alerts, 56 of them real fraud (89%), and stopped two thirds of the fraud value. It clearly beats a simple rule and a logistic regression baseline, and it scores a transaction in microseconds, so speed is not a constraint for real-time use.

---

## 1. Setup

```bash
python -m venv .venv
source .venv/Scripts/activate        # Windows Git Bash  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Download `creditcard.csv` from [Kaggle (ULB Credit Card Fraud)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at `dataset/creditcard.csv`.

Run the full pipeline (about 70 seconds):

```bash
python -m src.train
```

It prints the results table and writes to `reports/run/`:
- `results.csv` / `results.json`: metrics for every model, with the config used
- `alerts_lightgbm.csv`: the alert queue an analyst would see, with a reason for each alert

Every assumption (analyst capacity, cost per alert, split sizes, model settings) lives in `configs/default.yaml`. To test a different assumption, edit that file and re-run. The notebooks in `notebooks/` (`01_eda` to `05_explain`) walk through the analysis step by step.

---

## 2. Approach

### The data
284,807 card transactions over two days, of which 492 (0.17%) are fraud. Most columns (`V1`-`V28`) are anonymised, so we cannot know what they mean; we also have the amount and the time since the first transaction.

Four things we learned from exploring it shaped everything else:

- **Accuracy is useless here.** A model that never flags anything is 99.83% accurate.
- **Fraud arrives in bursts.** A quarter of all fraud happens in 4 of the 48 hours, probably a few attackers hitting repeatedly.
- **Night is riskier.** Legitimate traffic drops sharply at night; fraud does not.
- **Zero-amount transactions are 9 times riskier** than average, consistent with "test" transactions before a real theft.

### How we evaluated, so the results can be trusted
- **We split by time, not randomly.** The model trains on the first 33 hours, the threshold is chosen on the next 7 hours, and it is tested once on the final 7.7 hours. A random split would let the model see part of a fraud burst in training and "recognise" the rest in testing, which inflates results.
- **We removed 1,081 duplicate rows** so that copies could not appear in both training and testing.
- **We never tuned anything on the test set.**
- **We report uncertainty.** The test period contains only 74 frauds, so every headline number has a 95% confidence interval.

### What we measured
- **PR-AUC (0 to 1):** how well the model ranks fraud above legitimate transactions. The standard metric for rare-event problems.
- **Recall within capacity:** if analysts review as many alerts as they can (500 a day, so 159 in the test period), what share of all fraud do they catch?
- **Net savings:** fraud value stopped, minus the cost of reviewing alerts (assumed 5 per alert).

### The models
| Model | Role |
|---|---|
| Rule: flag the lowest values of V14 | No-ML baseline. V14 was the single strongest feature in our analysis. |
| Logistic regression | Simple, fast, fully explainable baseline |
| LightGBM (gradient-boosted trees) | Stronger model that captures combinations of features |
| Isolation Forest | Unsupervised anomaly detector, included for reference only |

---

## 3. Results

Test period: last 7.7 hours, 56,746 transactions, 74 frauds worth 7,728.

| Model | PR-AUC (95% CI) | Fraud caught within capacity | Alerts | Of which real fraud | Net savings |
|---|---|---|---|---|---|
| Rule (V14) | 0.64 (0.54 - 0.74) | 76% | 90 | 56% | 3,112 |
| Logistic regression | 0.74 (0.64 - 0.85) | 84% | 55 | 93% | 4,447 |
| **LightGBM** | **0.80 (0.71 - 0.88)** | 80% | 63 | 89% | **4,774** |
| Isolation Forest | 0.06 (0.04 - 0.08) | 18% | 1 | 0% | -5 |

**What this tells us**

1. **Machine learning adds real value.** Both ML models beat the single-feature rule on every measure.
2. **LightGBM is our recommendation.** It ranks fraud best and saves the most money, stopping 5,089 of the 7,728 fraud value. Its confidence interval overlaps logistic regression's, so the honest claim is "probably better"; logistic regression is a strong, simpler fallback.
3. **"Unusual" is not the same as "fraud".** Isolation Forest flags rare transactions, but most rare transactions are legitimate. It is useful at most as a secondary signal for brand-new attack types.
4. **Every alert comes with a reason**, e.g. `V14=-4.70 (+4.60); V4=2.40 (+2.42)`: the features that pushed the score up, and by how much. Producing it takes about 0.5 ms per alert.
5. **The false alarms are worth a second look.** 5 of LightGBM's 7 false alarms share the exact same amount (0.77) and nearly identical patterns. They may be fraud that was never labelled, which an analyst should check.

**A lesson from building it:** with common default settings, LightGBM scored only 0.25 on the test set and could not even fit its own training data. With so few fraud examples, the model built decision rules from just one or two cases and became unstable. Requiring more examples per rule (`min_child_samples=100`) and adding regularisation fixed it. Checking the training score is what revealed the problem.

---

## 4. Threshold: where we would operate, and why

**What each mistake costs PayGuard**

- **False alarm (legitimate transaction flagged):** analyst time, and if the payment is held, an annoyed customer and possibly a support call. Assumed cost: 5 per alert.
- **Missed fraud:** the full amount is lost, plus chargeback fees and reputational damage. Cost: at least the transaction amount.

Missing an average fraud (122) costs about 24 times a false alarm, so missed fraud is the bigger risk. But many frauds are tiny (half are under 9.25), and for those a review costs more than the loss. So "flag as much as possible" is the wrong answer; the threshold has to balance both costs.

**How we set it.** On the validation period we chose the score threshold that maximises net savings without exceeding analyst capacity, then applied it unchanged to the test period. For LightGBM that is a score of 0.27: 63 alerts, 56 real frauds, 7 false alarms, 66% of the fraud value stopped.

**Recommendation**
- **Operate below full capacity.** LightGBM's first 60 alerts contain 55 frauds; the next 240 add only 7. Beyond roughly 60-160 alerts, extra reviews are almost all false alarms.
- **Start with alerts only, no automatic blocking,** and let PayGuard's risk team adjust the threshold using their real review costs and capacity (two lines in `configs/default.yaml`).
- **Re-check the threshold regularly.** The fraud rate shifted between our validation and test periods (0.10% to 0.13%), and the best threshold moves with it.

---

## 5. Real-time inference: how it changes the approach

Each transaction must be scored inside the payment flow, before it is approved. That has five consequences:

1. **Only information available at that moment can be used.** No "was this later disputed", no averages that include future transactions. Training data must be built the same way, or offline results will look better than live ones.
2. **The most useful features are live counters, which this dataset does not have.** In a mobile wallet the strongest signals are things like "transfers from this account in the last 10 minutes", "first transfer to this recipient", "new device" or "SIM changed recently". These need customer, device and recipient IDs and a fast store of running counts.
3. **Training and live scoring must compute features with the same code.** Here, one function (`build_features`) produces features for every split; in production the same logic must serve both, or the live model sees different inputs than it was trained on.
4. **Speed is not the bottleneck.** LightGBM scores a transaction in about 3 microseconds on a normal CPU; fetching the features takes far longer. A fallback rule is needed for when the feature store is slow or down.
5. **Fraud labels arrive weeks late.** Confirmed fraud comes from chargebacks, so the model must be monitored for drift and retrained on a schedule, using the same time-based evaluation as here.

This favours fast, explainable models (gradient-boosted trees, logistic regression) and features an analyst can read, since every decision needs a reason.

---

## 6. What we cut, and why

- **Hyperparameter tuning and ensembles:** the brief asks for reasoning over leaderboard gains, and with 74 test frauds small gains could not be measured anyway.
- **Deep learning:** no case for it on 30 anonymised numeric columns.
- **Resampling (SMOTE, oversampling, undersampling):** not needed. Class weighting and a cost-based threshold handle the imbalance, and resampling distorts the model's probabilities.
- **Time-of-day feature:** two nights of data is too little evidence to learn a daily pattern.
- **Velocity, device and network (mule) features:** impossible without customer and device IDs; the first thing to build with PayGuard's own data.
- **Serving code (API, feature store):** out of scope for a feasibility prototype; covered in the note above and in the production memo.

## 7. Limitations

- One test period with 74 frauds: results carry real uncertainty (about +/-0.08 PR-AUC).
- Cost and capacity figures are placeholders until PayGuard's risk team provides real ones.
- The data is two days of 2013 European card transactions, not a Pakistani mobile wallet. Wallet fraud (SIM swap, social engineering, mule accounts, agent fraud) will look different and needs PayGuard's own labelled data.

---

## Repository layout

```
configs/default.yaml   all assumptions and model settings
src/
  data.py        loading, de-duplication, time-based split
  features.py    feature building (same function for every split)
  evaluate.py    metrics, alert budget, threshold choice, confidence intervals
  models.py      the four models
  explain.py     reason codes for each alert
  train.py       runs everything: python -m src.train
notebooks/       01_eda, 02_split, 03_evaluation, 04_models, 05_explain
reports/         charts and run outputs
```
