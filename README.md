# Telco customer churn prediction

An educational binary-classification project by **Satyam Kumar Singh** for Thiranex Task 2. It compares ways to prioritize customers for retention review on the public IBM Telco sample. The original [assignment notebook](Thiranex_Task_2_Predictive_Modeling_Telco_Churn%20%281%29.ipynb) remains unchanged for provenance. Its historical results are not the benchmark below: the notebook compares and selects models using the same test set.

## Workflow

```mermaid
flowchart LR
  A[IBM CSV] --> B[Validate schema and group identical model inputs]
  B --> C[Development partition]
  B --> D[Locked test partition]
  C --> E[5-fold grouped stratified CV]
  E --> F[Select model by mean average precision]
  F --> G[Set threshold from out-of-fold scores]
  G --> H[Refit on development data]
  H --> I[Score holdout once and export diagnostics]
  D --> I
  H --> J[Local Streamlit demo]
```

- One grouped, stratified five-way split sets aside its first fold as the holdout. Identical feature vectors cannot cross splits, even with different labels. No customer ID, target, gender or senior status is used as a model input.
- Imputation, scaling and encoding are fitted on each fold's training data. Blank `TotalCharges` values are treated as missing. The baseline predicts the observed positive prior.
- Model selection uses mean validation average precision (area under the precision-recall curve as defined by scikit-learn), with ROC-AUC as a tie-breaker. The threshold maximizes F2 on development out-of-fold scores subject to a 0.45 precision floor, giving missed churners extra weight. If no point meets the floor, the default threshold is 0.50. The selected model is refit once on development data and assessed on the untouched holdout for this run. The public dataset itself has been used previously; this is not independent external validation.

## Reproduce locally (Python 3.13)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe train.py --download
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

On macOS/Linux, use `.venv/bin/python` instead. Without network access, provide the sample using `python train.py --data path/to/Telco-Customer-Churn.csv`. The download option fetches the [pinned IBM source](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv) only if the CSV does not exist. The run records the input SHA-256 in `artifacts/metrics.json`. Keep data and generated model files local; do not load pickled artifacts from unknown sources.

## Verified results

The pinned IBM CSV contains 7,043 rows in 6,972 distinct input groups. The development set used 5,631 rows; the holdout has 1,412 rows, of which 389 (27.5%) are churners. Below are measured Windows results with Python 3.13.11 and scikit-learn 1.7.2. The full [metrics JSON](docs/verified-metrics.json) records the input hash, seeds and versions.

| Candidate | 5-fold mean validation AP | 5-fold mean validation ROC-AUC |
|---|---:|---:|
| Random forest (selected) | 0.6530 | 0.8465 |
| Logistic regression | 0.6493 | 0.8471 |
| Logistic regression (balanced class weights) | 0.6484 | 0.8468 |
| Decision tree | 0.6043 | 0.8304 |
| Prior-only baseline | 0.2629 | 0.5000 |

Random forest narrowly led on average precision; the differences versus logistic models are small relative to fold-to-fold variation. On the held-out sample it scored **0.8406 ROC-AUC** and **0.6776 AP**. The 0.21 cutoff was selected before looking at the holdout.

| Holdout cutoff | Precision | Recall | F1 | F2 | True positives | False positives |
|---|---:|---:|---:|---:|---:|---:|
| Default 0.50 | 66.56% | 51.16% | 0.5785 | 0.5364 | 199 | 100 |
| Validation-selected 0.21 | 48.28% | 86.38% | 0.6194 | 0.7460 | 336 | 360 |

The lower cutoff found 137 additional actual churners but generated 260 additional false alerts. Use a deployment-specific decision policy before acting on a score.

![Measured ROC and precision-recall curves on the holdout](docs/holdout-curves.png)

## Limitations

This is a cross-sectional sample, not a forecast for a dated customer cohort. It does not establish impact of a retention offer, probability calibration, subgroup fairness, or performance on current telecom traffic. Removing demographic fields does not remove proxy features or guarantee fairness. Threshold choice trades precision for recall, and the validation precision floor is not guaranteed on unseen data. The demo is local and should be used only with fictitious inputs.

Source and attribution: [IBM Telco Customer Churn project](https://github.com/IBM/telco-customer-churn-on-icp4d) and the assignment references in the original notebook.
