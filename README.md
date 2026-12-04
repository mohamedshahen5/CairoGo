# CairoGo Operations — Team Submission (Pack v00)

**Private GitHub Repository:** https://github.com/mohamedshahen5/CairoGo  
**Team ID (Leader):** `20236025` | **Data Pack Version:** `0` (`CairoGo_pack_v00`)

---

## 1. Team Roster & Task Attribution

| Role | Student | ID | Responsibilities |
|---|---|---|---|
| **Member A** | Mohamed Khaled | `20236084` | **Part 1 (Tasks 1, 2, 6):** Data audit (join loss, unit shift `distance_km` on `2026-08-26`, target leakage removal, `zone_type` confounding), MNAR missingness analysis, recent-period degradation repair (`prep.py`), and shared chronological split (`FROZEN_CUT_DATE = 2026-08-12`). |
| **Member B** | Reem Youssef | `20236040` | **Part 1 (Tasks 3, 3b, 8):** Chronological model comparison (Logistic Regression, HistGradientBoosting, scaled & unscaled kNN, scaled & unscaled MLPClassifier), final model export (`model.joblib`), `predict.py` CLI, and `holdout_predictions.csv`. |
| **Member C** | Rahma Hisham | `20236034` | **Part 1 (Tasks 4, 5, 7):** Customer segmentation (`KMeans`, $k=5$, `segments.csv`), from-scratch Local-k kNN research across 5 forward-in-time resamples, and NLP review classification disagreement analysis (Naive Bayes vs. Linear SVM). |
| **Member D (Leader)** | Jana Ayman | `20236025` | **Part 2, Part 3 & Final Assembly:** Customer history builder (`build_history.py`, `customer_history.csv`), constrained decision policy (`policy.py`, `decisions.csv`), Part 2 validation analyses (baseline comparison, segment-informed policy test, Platt calibration, bootstrap uncertainty, error by `pickup_zone_type`), FastAPI + Docker service (`service/`), Streamlit dashboard (`dashboard/`), final merged `results.json`, `team_analysis.ipynb`, and `T_20236025.zip`. |

---

## 2. Final Prediction Model & Decision Policy

- **Final Model (`predict.py` + `model.joblib`):** `HistGradientBoostingClassifier(random_state=0)` wrapped in a `scikit-learn==1.8.0` `ColumnTransformer` + `Pipeline` using `prep.clean_requests(..., is_training=False)` to standardize legacy zone names (`Agouza` -> `Agouza District`, `Badr City` -> `Badr City District`), repair post-`2026-08-26` `distance_km` miles-to-km unit shifts ($\times 1.609344$), strip leakage columns, and impute missing values.
  - Chronological validation (`2026-08-12` to `2026-08-25`): **ROC-AUC = 0.9393**, **Recall@15% = 0.6113** (95% bootstrap CI: `[0.5843, 0.6381]`), **Brier = 0.0705**. Outperforms Logistic Regression (`0.8439`), scaled kNN (`0.8621`), Local-k (`0.8875`), and MLPClassifier (`0.9226`), so `nn_decision` is `"do_not_deploy"`.
- **Final Decision Policy (`policy.py` — `proposed`):** Lagrangian shadow-price sweep on budget ($\lambda \ge 0$, maximizing $\text{EIB} - \lambda \cdot \text{cost}$ with safe budget-fitting downgrade) followed by a deterministic marginal-benefit-per-EGP upgrade pass, strictly respecting capacity ($\lfloor 0.15 N \rfloor$), budget ($3 N$ EGP), and `REASSIGN_DRIVER` eligibility ($\text{eta\_estimate\_min} > 5$).
  - On the public holdout ($N = 2,782$, capacity $= 417$, budget $= 8,346$ EGP), `proposed` achieves **9,930.04 EGP** estimated incremental benefit (simulated under `DECISION_RULES.json` assumptions) using all `417 / 417` slots and `8,345 / 8,346` EGP (`200 OFFER_INCENTIVE`, `126 REASSIGN_DRIVER`, `91 CONTACT_CUSTOMER`), outperforming `cost_aware` (`9,257.56` EGP), `top_risk_contact` (`3,849.79` EGP), and `no_action` (`0.00` EGP).
- **Operational Recommendation:** Deploy `predict.py` + `policy.py` with individual pre-request `customer_history.csv` failure-loss estimates (do **not** replace individual loss with cluster averages, which reduced simulated benefit by `487.50` EGP on `recent_labelled.csv`), and review midtown dispatch triggers where `83.9%` of failures fall outside the global top-15% risk band.

---

## 3. How to Reproduce & Verify

```bash
# 1. Build customer history from data pack
python build_history.py CairoGo_pack_v00

# 2. Generate holdout predictions and decisions
python predict.py --input CairoGo_pack_v00/holdout_inputs.csv --output holdout_predictions.csv
python policy.py --input CairoGo_pack_v00/holdout_inputs.csv --predictions holdout_predictions.csv --output decisions.csv --summary dashboard/summary.json

# 3. Run FastAPI service (or build Docker image)
uvicorn service.app:app --host 127.0.0.1 --port 8000
python service/test_request.py http://127.0.0.1:8000 CairoGo_pack_v00/holdout_inputs.csv

# 4. Run Streamlit dashboard
streamlit run dashboard/app.py
```
