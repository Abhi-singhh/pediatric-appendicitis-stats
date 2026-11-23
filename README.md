# Pediatric Appendicitis: Statistical Analysis and Prediction Models

Which findings separate children who have appendicitis from children who do not, and can a model built on routine data do better than the Alvarado clinical score?

This project answers both questions with classical statistics (hypothesis tests, logistic regression with odds ratios) and machine learning (random forest, gradient boosting), and compares them honestly.

## Data

Regensburg Pediatric Appendicitis dataset (UCI Machine Learning Repository, id 938): 782 children admitted with abdominal pain to Children's Hospital St. Hedwig, Regensburg, Germany, 2016 to 2021. Marcinkevičs et al., *Medical Image Analysis*, 2023.

Outcome: `Diagnosis` (1 = appendicitis, 0 = no appendicitis).

## Cleaning

| Step | Result |
|---|---|
| Removed rows with no diagnosis | 782 to 780 children (463 appendicitis, 317 no appendicitis) |
| Removed `Management`, `Severity`, `Length_of_Stay` | All three are known only after diagnosis, so keeping them would leak the answer |
| Removed columns more than 50% missing | 18 columns dropped (mostly ultrasound findings) |
| Final table | 780 children, 15 numeric and 19 categorical features |

Remaining missing values (up to 36% for `Appendix_Diameter`) are filled inside each cross-validation fold: median for numbers, most common value for categories.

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

## 2. Hypothesis tests

- Numeric features: Welch t-test and Mann-Whitney U test (lab values are skewed, so Mann-Whitney is the main test).
- Categorical features: chi-square test of independence.
- 34 tests were run, so p-values were adjusted with the Holm method.

**18 of 34 features stayed significant after Holm correction** (adjusted p < 0.05). The strongest were appendix diameter, appendix visible on ultrasound, Alvarado score, CRP, WBC count, and peritonitis. Full table: `results/hypothesis_tests.csv`.

## 3. Logistic regression (odds ratios)

Complete-case model on 491 of 780 children, with CRP log-transformed because it is highly skewed.

| Predictor | Odds ratio | 95% CI | p |
|---|---|---|---|
| Appendix diameter (per mm) | 6.84 | 4.37 to 10.69 | < 0.001 |
| Nausea (yes vs no) | 3.20 | 1.34 to 7.66 | 0.009 |
| WBC count (per unit) | 1.14 | 1.05 to 1.24 | 0.002 |
| log CRP | 1.35 | 0.98 to 1.85 | 0.064 |

After adjusting for the other predictors, body temperature, loss of appetite, peritonitis, sex, and age were not significant. Full table: `results/odds_ratios.csv`.

## 4. Prediction models vs the Alvarado score

Stratified 5-fold cross-validation. Imputation and scaling are fitted inside each fold. The Alvarado and pediatric appendicitis scores were removed from the model inputs so the comparison with them is fair. Threshold 0.5 for the models, Alvarado score of 7 or more for the baseline.

| Model | AUC | Sensitivity | Specificity |
|---|---|---|---|
| Logistic regression | 0.952 | 0.892 | 0.890 |
| Random forest | 0.959 | 0.924 | 0.858 |
| Gradient boosting | 0.963 | 0.918 | 0.896 |
| Alvarado score ≥ 7 | 0.733 | 0.521 | 0.792 |

![ROC curves](figures/roc_curves.png)

All three models clearly beat the Alvarado score. Simple logistic regression came within 0.011 AUC of gradient boosting, so the extra complexity buys very little here.

## Limitations

- **Single centre, retrospective.** One German hospital. The results may not transfer to other hospitals or populations, and there is no external validation set.
- **Ultrasound dependence.** Appendix diameter is the strongest predictor and comes from ultrasound, so these models describe children who have already had an ultrasound, not the first assessment in the emergency department.
- **Informative missingness.** `Appendix_Diameter` is missing far more often when the appendix was not seen on ultrasound, which is more common in children without appendicitis. Median imputation ignores this. Multiple imputation, or a missing-value indicator, is the natural next step.
- **Quasi-separation.** The logistic regression warned that about 22% of children can be classified perfectly, mainly from appendix diameter, so its odds ratio and confidence interval are less stable than they look.
- **Complete-case regression.** Children with any missing predictor were dropped from the odds-ratio model, which may bias it toward children with complete ultrasound records.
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
- `results/hypothesis_tests.csv`, `results/odds_ratios.csv`, `results/model_comparison.csv`
- `figures/roc_curves.png`
