# Pre-transplant C1q-Binding Anti-A/B Antibody and Intraoper-ative Blood Loss Are Associated with Moderate-to-Severe An-tibody-Mediated Rejection in ABO-Incompatible Living Donor Liver Transplantation: A Case Series of Three Patients<img width="442" height="147" alt="image" src="https://github.com/user-attachments/assets/1faa4aac-ce0d-4b19-960a-ef3e4da57d0c" />


Code and de-identified data for the exploratory machine-learning classification of
**moderate-to-severe antibody-mediated rejection (AMR)** after **ABO-incompatible living donor liver
transplantation (ABO-I LDLT)**, reported in the accompanying manuscript (journal *Antibodies*).

The study's central finding is that severe AMR occurred only when a recipient combined a
**positive pre-transplant Total C1q MFI ratio (≥ 2.0)** with **low intraoperative blood loss
(< 2000 mL)**. This repository contains the supporting classifier comparison, label-permutation
test, and SHAP analysis.

> **Note on scope.** With only 3 severe-AMR events among 24 recipients, this analysis is
> **hypothesis-generating**, not a validated predictive model. See the manuscript's Limitations.

## Data

`liverdata8.2.xlsx` — one sheet, 24 ABO-I LDLT recipients × 34 columns. Fully de-identified
(no names, dates, or medical-record numbers). The target is the last column, `Severe Rejection`
(1 = severe AMR, 0 = no severe rejection).

Key columns:

| Column | Meaning |
|---|---|
| `Age Recipient`, `Male Recipient`, `Age Donor`, `Male Donor` | demographics |
| `Relationship to recipient` | donor–recipient relationship (categorical) |
| `AtoO`, `BtoO`, `AtoB`, `BtoA`, `ABtoA` | ABO incompatibility pattern (one-hot; AB→O and AB→B fall in none and are grouped as "Other") |
| `Liver Disease` | primary liver disease (categorical) |
| `LeftLobe` | graft type (1 = left lobe) |
| `Na`, `Cr`, `Tbil`, `PTINR`, `MELD` | pre-transplant labs / MELD score |
| `CDC … `, `FCXM … `, `Pre-transplant Luminex Class I/II DSA` | crossmatch / DSA results |
| `Anti-A antibody`, `MTS IgG antibody titer` | anti-A/B antibody status and titer |
| `Total IgG / IgG1–IgG4 / Total C1q MFI ratio` | flow-cytometry anti-A/B antibody indices (positive > 2.0) |
| `Blood loss` | intraoperative blood loss (mL) |
| `Severe Rejection` | **target** (1 = severe AMR) |

## Methods (reproduced by this code)

- 12 candidate classifiers (penalized logistic regression, LDA, naïve Bayes, kNN, linear/RBF SVM,
  decision tree, random forest, extra trees, gradient boosting).
- Performance estimated by pooled **leave-one-out cross-validation (LOOCV)** with balanced class weights.
- Statistical significance of the best model assessed by a **1000-fold label-permutation test**.
- Feature contributions summarised with **SHAP** values from the model refit on the full data.

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh           # runs the full pipeline
# or run individual steps:
python classify_rejection.py   # model comparison -> model_comparison.csv
python classify_plots.py       # ROC curves + feature ranking
python permutation_test.py     # 1000-fold permutation test -> permutation_test.csv
python shap_best.py            # SHAP plots for the best model
```

## Outputs (included for transparency)

`model_comparison.csv`, `feature_ranking.csv`, `permutation_test.csv`,
`shap_best_importance.csv`, `roc_curves.png`, `shap_best_bar.png`, `shap_best_dot.png`.

## Citation

Egawa H, Ishizuka T, Iwadoh K, et al. *Pre-transplant C1q-Binding Anti-A/B Antibody and
Intraoperative Blood Loss Empirically Predict Severe Antibody-Mediated Rejection in
ABO-Incompatible Living Donor Liver Transplantation.* (in preparation / under review),
*Antibodies*.

## License

Code is released under the MIT License (see `LICENSE`). The de-identified dataset is provided
for academic reproducibility; please cite the manuscript above if you use it.
