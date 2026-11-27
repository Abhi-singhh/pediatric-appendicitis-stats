# Pediatric Appendicitis: Statistical Analysis and Prediction Models

Which findings separate children who have appendicitis from children who do not, how stable are those findings, and can a model built on routine data do better than the Alvarado clinical score?

This project answers those questions with classical statistics (hypothesis tests, effect sizes, linear and logistic regression, survival analysis, multiple imputation) and machine learning (random forest, gradient boosting), and compares the approaches honestly.

## Data

Regensburg Pediatric Appendicitis dataset (UCI Machine Learning Repository, id 938): 782 children admitted with abdominal pain to Children's Hospital St. Hedwig, Regensburg, Germany, 2016 to 2021. Marcinkevičs et al., *Medical Image Analysis*, 2023.

Main outcome: `Diagnosis` (1 = appendicitis, 0 = no appendicitis).

## Cleaning

| Step | Result |
|---|---|
| Removed rows with no diagnosis | 782 to 780 children (463 appendicitis, 317 no appendicitis) |
| Removed `Management`, `Severity`, `Length_of_Stay` from the diagnosis analysis | All three are known only after diagnosis, so keeping them would leak the answer |
| Removed columns more than 50% missing | 18 columns dropped (mostly ultrasound findings) |
| Final table | 780 children, 15 numeric and 19 categorical features |

## 1. Descriptive comparison (Table 1)

Median (IQR), appendicitis vs no appendicitis:

| Feature | No appendicitis | Appendicitis |
|---|---|---|
| WBC count | 9.0 (7.1 to 12.2) | 14.3 (10.3 to 17.7) |
| CRP | 1.0 (0.0 to 10.8) | 16.0 (3.0 to 51.0) |
| Appendix diameter (mm) | 5.0 (4.0 to 5.5) | 8.2 (7.0 to 10.0) |
| Alvarado score | 5.0 (3.0 to 6.0) | 7.0 (5.0 to 8.0) |
| Pediatric appendicitis score | 4.0 (3.0 to 6.0) | 6.0 (4.0 to 7.0) |

Red cell count, hemoglobin, RDW, and platelet count were almost identical between groups.

## 2. Hypothesis tests and effect sizes

- Numeric features: Welch t-test and Mann-Whitney U test (lab values are skewed, so Mann-Whitney is the main test).
- Categorical features: chi-square test of independence.
- 34 tests in total, so p-values were adjusted with the Holm method.

**18 of 34 features stayed significant after Holm correction.** The strongest were appendix diameter, appendix visible on ultrasound, Alvarado score, CRP, WBC count, and peritonitis.

Effect sizes (appendicitis minus no appendicitis, Welch 95% CI):

| Feature | Mean difference | 95% CI | Cohen's d |
|---|---|---|---|
| Appendix diameter (mm) | 3.66 | 3.36 to 3.96 | 1.85 |
| WBC count | 3.95 | 3.26 to 4.65 | 0.79 |
| Neutrophil % | 10.43 | 8.30 to 12.57 | 0.77 |
| CRP | 33.19 | 26.31 to 40.06 | 0.60 |
| Body temperature (°C) | 0.29 | 0.15 to 0.42 | 0.32 |

Cramér's V: appendix visible on ultrasound 0.43, peritonitis 0.37, free fluids 0.21, nausea 0.17.

**ANOVA:** WBC count rose with peritonitis (median 10.6 none, 14.7 local, 16.1 generalized). Levene's test showed unequal variances (p = 0.029), so Kruskal-Wallis is the primary result (p < 0.001); one-way ANOVA agreed (p < 0.001).

**Correlation (Spearman):** WBC and neutrophil % were strongly correlated (r = 0.73), so they carry overlapping information. WBC and CRP were moderately correlated (r = 0.44, p < 0.001).

Files: `results/hypothesis_tests.csv`, `results/effect_sizes.csv`.

## 3. Linear regression: what explains CRP?

OLS on log(CRP + 1), 767 children, R² = 0.36. Holding the other variables fixed, children with appendicitis had about 2.4 times higher (CRP + 1) (coefficient 0.88, 95% CI 0.67 to 1.09), each 1 °C of temperature about 1.9 times higher (0.63, 0.52 to 0.74), and each unit of WBC about 8% higher (0.077, 0.056 to 0.097). Age had no effect (p = 0.51).

## 4. Logistic regression and missing-data sensitivity

The same predictors were fitted two ways: on complete cases only, and on all 780 children with multiple imputation (20 imputed datasets, iterative imputation including the outcome, pooled with Rubin's rules).

| Predictor | Complete cases (n = 491) OR (95% CI) | Multiple imputation (n = 780) OR (95% CI) |
|---|---|---|
| Appendix diameter, per mm | 6.84 (4.37 to 10.69) | 2.76 (2.24 to 3.39) |
| WBC count, per unit | 1.14 (1.05 to 1.24) | 1.07 (1.01 to 1.13) |
| Nausea | 3.20 (1.34 to 7.66) | 1.30 (0.74 to 2.26) |
| Local peritonitis | 3.03 (0.89 to 10.27) | 2.87 (1.47 to 5.61) |
| Generalized peritonitis | 2.13 (0.28 to 16.25) | 4.34 (1.15 to 16.45) |
| log CRP | 1.35 (0.98 to 1.85) | 1.03 (0.87 to 1.23) |

**The odds ratios depend heavily on how missing ultrasound data is handled.** The complete-case model keeps only children whose appendix was measured, and it showed quasi-separation (about 22% of children perfectly predicted), which inflates its estimates. Multiple imputation uses everyone but assumes the data are missing at random given the other variables, which is only partly true here (see Limitations). Appendix diameter and WBC count stay significant under both approaches; nausea does not.

Files: `results/odds_ratios.csv`, `results/odds_ratios_multiple_imputation.csv`.

## 5. Prediction models vs the Alvarado score

Stratified 5-fold cross-validation, with imputation and scaling fitted inside each fold. The Alvarado and pediatric appendicitis scores were removed from the model inputs so the comparison with them is fair. 95% CIs come from 1,000 bootstrap resamples of the cross-validated predictions. Threshold 0.5 for the models, Alvarado score of 7 or more for the baseline.

| Model | AUC (95% CI) | Sensitivity | Specificity |
|---|---|---|---|
| Logistic regression | 0.952 (0.938 to 0.965) | 0.892 | 0.890 |
| Random forest | 0.959 (0.947 to 0.971) | 0.924 | 0.858 |
| Gradient boosting | 0.963 (0.951 to 0.975) | 0.918 | 0.896 |
| Alvarado score ≥ 7 | 0.733 (0.698 to 0.768) | 0.521 | 0.792 |

![ROC curves](figures/roc_curves.png)

The three models' intervals overlap, so none is clearly better than the others, and simple logistic regression is enough. All three are clearly better than the Alvarado score.

**Feature importance** (permutation importance on a held-out 20% split, gradient boosting, drop in AUC when shuffled): appendix diameter 0.185, appendix visible on ultrasound 0.084, peritonitis 0.029, CRP 0.028, WBC count 0.016. Everything else was below 0.01. This comes from one split, so treat the exact ranking as approximate.

Files: `results/model_comparison.csv`, `results/auc_bootstrap_ci.csv`, `results/feature_importance.csv`.

## 6. Survival analysis: time to discharge

For the 454 children with appendicitis and complete data, time to discharge (`Length_of_Stay`, days) was analysed with discharge as the event.

- **Kaplan-Meier:** median stay 7 days for complicated appendicitis vs 4 days for uncomplicated (log-rank p < 0.001).
- **Cox regression** (a hazard ratio below 1 means slower discharge):

| Predictor | Hazard ratio (95% CI) | p |
|---|---|---|
| Complicated appendicitis | 0.26 (0.20 to 0.34) | < 0.001 |
| log CRP | 0.89 (0.84 to 0.95) | 0.001 |
| Age | 1.00 (0.98 to 1.03) | 0.93 |
| WBC count | 1.01 (0.99 to 1.02) | 0.54 |
| Male | 1.08 (0.89 to 1.32) | 0.43 |

Concordance 0.73.

![Kaplan-Meier](figures/km_length_of_stay.png)

## Limitations

- **Single centre, retrospective.** One German hospital. The results may not transfer to other hospitals or populations, and there is no external validation set.
- **Ultrasound dependence.** Appendix diameter is the strongest predictor and comes from ultrasound, so these models describe children who have already had an ultrasound, not the first assessment in the emergency department.
- **Informative missingness.** `Appendix_Diameter` is missing far more often when the appendix was not seen on ultrasound, which is more common in children without appendicitis. Both the complete-case and the imputed odds ratios are affected by this, which is why they differ so much.
- **Quasi-separation** in the complete-case logistic regression makes its estimates less stable than they look.
- **Bootstrap of cross-validated predictions.** The AUC intervals resample predictions rather than refitting models, so they are approximate.
- **Survival analysis.** Length of stay is recorded in whole days, every child was discharged (no censoring), and the proportional-hazards assumption was not formally tested.
- **Fixed thresholds.** Sensitivity and specificity use a 0.5 threshold. A clinical tool would choose the threshold based on the cost of a missed appendicitis.

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook appendicitis_analysis.ipynb
```

Then run all cells. The dataset downloads automatically through `ucimlrepo`.

## Files

- `appendicitis_analysis.ipynb`: full analysis
- `results/`: hypothesis tests, effect sizes, odds ratios (complete case and multiple imputation), model comparison, bootstrap AUC intervals, feature importance
- `figures/roc_curves.png`, `figures/km_length_of_stay.png`
