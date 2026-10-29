# Does the Way We Handle Missing Risk Factors Change Breast Cancer Prediction? Comparing Imputation Methods and Models on the BCSC Risk Estimation Dataset

> DATA 5100 group project. Most risk factors in the Breast Cancer Surveillance Consortium (BCSC) data are often recorded as "unknown". Only 12% of mammograms have every factor recorded. We compare eight ways of handling these unknown values, using three simple models, for predicting a breast cancer diagnosis within one year of a screening mammogram. We also test whether a missing answer is itself a sign of risk.

---

## Project Overview

- **Research question:** How does the missing-data strategy affect (a) how accurately unknown values can be recovered and (b) how well logistic regression, random forest and gradient boosting predict breast cancer?
- **Outcome (y):** `cancer`, meaning invasive breast cancer or DCIS diagnosed within one year of the mammogram (0.49% of mammograms).
- **Predictors (X):** 12 categorical risk factors: age group, menopausal status, breast density, race, Hispanic ethnicity, BMI, age at first birth, number of first-degree relatives with breast cancer, previous breast procedure, result of last mammogram, surgical menopause and hormone therapy.
- **Domain:** Healthcare and cancer screening.
- **Compute:** Everything runs on a laptop or Google Colab. The full comparison takes about 5 minutes on a 10-core laptop; expect it to be slower on Colab. No deep learning is used.

### Missing-data strategies compared

| Strategy | Idea | Key reference |
|---|---|---|
| Complete case | Drop any mammogram with an unknown value | Little & Rubin; Sterne et al. 2009 |
| Unknown as its own category | "Unknown" is treated as one more level of the variable | Groenwold et al. 2012; Sperrin et al. 2020 |
| Mode | Fill in the most common known value | Jerez et al. 2010 |
| Mode within age group | Fill in the most common value for women in the same age group | Andridge & Little 2010 |
| Mode within age group + missing indicators | As above, plus a 0/1 "was unknown" flag per variable | Groenwold et al. 2012; van Smeden et al. 2020 |
| Random hot deck within age group | Fill in a random known value from the same age group | Andridge & Little 2010 |
| k-nearest neighbours (k=10) | Count-weighted vote of the 10 most similar fully observed women | Troyanskaya et al. 2001; Jerez et al. 2010 |
| MICE | Chained multinomial logistic regressions with 5 random imputations, pooled | van Buuren & Groothuis-Oudshoorn 2011 |
| missForest | Chained random forests | Stekhoven & Bühlmann 2012 |

All imputers are fitted on the training split only, and none of them use the outcome.

**Models:** logistic regression, random forest and histogram gradient boosting. All models and metrics are weighted by `count`.

**Evaluation:**
1. *Imputation quality.* Hide 30% of known values in the fully observed validation records, then measure how often each method recovers the true value (accuracy) and how well it preserves the distribution (total variation distance).
2. *Prediction.* Report validation ROC-AUC with a paired Poisson-bootstrap 95% CI, the AUC difference compared with unknown-as-category, average precision, Brier score, the expected/observed (E/O) ratio, and AUC on complete records versus records with unknowns.

---

## Project Structure

```
├── data/
│   ├── risk.txt                              # BCSC Risk Estimation dataset (aggregated; primary file)
│   └── risk_rand.txt                         # One randomly chosen mammogram per woman (sensitivity check)
├── code/
│   ├── group_project_code.ipynb              # Loading, labelling and exploratory data analysis
│   ├── imputation_methods.py                 # Imputation methods, models and weighted metrics (reusable module)
│   └── imputation_model_comparison.ipynb     # Missingness analysis + Experiments 1 and 2
├── reports/
│   ├── project_proposal.docx
│   ├── progress_report.docx
│   ├── results_by_strategy_and_model.csv     # Experiment 2: 8 strategies x 3 models
│   ├── results_baselines_and_complete_case.csv
│   ├── imputation_accuracy.csv / imputation_tvd.csv   # Experiment 1
│   ├── imputed_bmi_distribution.csv
│   ├── missingness_by_variable.csv
│   ├── unknown_vs_known_rates.csv / unknown_adjusted_odds_ratios.csv
│   ├── imputation_runtime_seconds.csv
│   └── figures/                              # auc_by_strategy_and_model.png, imputation_quality.png
├── requirements.txt
└── README.md
```

---

## Data

- **Source:** Breast Cancer Surveillance Consortium (BCSC), *Risk Estimation Dataset*. Documentation and data dictionary (W. Barlow, August 2006): <https://www.bcsc-research.org/index.php/datasets/rfdataset/dataset>
- **Description:** 2,392,998 screening mammograms from 1996–2002 for women aged 35–84 with no prior breast cancer. The files are space-delimited and have no header. Each row is a unique combination of risk factors, and `count` gives the number of mammograms with that combination, so every analysis is weighted by `count`.
  - `risk.txt`: 280,660 rows covering 2,392,998 mammograms and 11,638 cancers. This is our primary file.
  - `risk_rand.txt`: 181,903 rows covering 1,007,660 women and 7,319 cancers. It is used as a sensitivity check. **Do not merge it with `risk.txt`**, because the same women appear in both files.
  - Columns: `menopaus agegrp density race hispanic bmi agefirst nrelbc brstproc lastmamm surgmeno hrt invasive cancer training count`
  - The code `9` means unknown, except for `agegrp`, where 9 means ages 75–79. `surgmeno` and `hrt` only apply to postmenopausal women, so we recode them to `8` ("not applicable") for all other women. This value is structural and is never imputed.
  - `training` is the BCSC's own 75% training / 25% validation split, which we use as provided.

---

## How to Run

```bash
pip install -r requirements.txt
cd code            # paths are relative to ../data
jupyter nbconvert --to notebook --execute --inplace group_project_code.ipynb
jupyter nbconvert --to notebook --execute --inplace imputation_model_comparison.ipynb
```

**On Google Colab:** run `!git clone <repo url>` and then `%cd DATA5100_group_project/code`, so that `imputation_methods.py` can be imported and `../data` resolves.

---

## Preliminary Results

These results use the validation split of `risk.txt` (597,859 mammograms, 2,871 cancers).

**ROC-AUC by strategy and model** (95% bootstrap CIs are in `reports/results_by_strategy_and_model.csv`):

| Strategy | Logistic regression | Random forest | Gradient boosting |
|---|---|---|---|
| Unknown as its own category | **0.640** | 0.636 | **0.648** |
| Mode | 0.635 | 0.636 | 0.642 |
| Mode within age group | 0.638 | 0.636 | 0.644 |
| Mode within age group + missing indicators | 0.637 | 0.635 | **0.648** |
| Random hot deck within age group | 0.637 | 0.634 | 0.640 |
| k-nearest neighbours | 0.632 | 0.633 | 0.638 |
| MICE | 0.634 | 0.638 | 0.640 |
| missForest | 0.636 | 0.637 | 0.642 |
| *Reference: age group only (logistic regression)* | 0.600 | | |
| *Complete case (scored on complete records only)* | 0.619 | 0.581 | 0.622 |

**Imputation quality** (mean across the 11 variables, with values hidden at random):

| Method | Accuracy | Distribution distortion (TVD) |
|---|---|---|
| Mode | 72.5% | 0.27 |
| Mode within age group | 74.5% | 0.17 |
| Random hot deck within age group | 63.9% | 0.06 |
| k-nearest neighbours | 69.0% | 0.06 |
| MICE | 63.3% | 0.06 |
| missForest | 74.2% | 0.13 |

**Takeaways so far**
- Keeping "unknown" as its own category was best or joint-best for prediction. With gradient boosting, every imputation method lowered AUC significantly (paired difference −0.005 to −0.011). The exception was mode imputation with missing indicators, which matched it.
- The missingness is informative. After adjusting for the other factors, an unknown density (OR 1.39), menopausal status (OR 1.28), last mammogram result (OR 1.18) or hormone therapy (OR 1.16) is linked to higher cancer risk. Imputing these values removes that signal.
- The most accurate imputers (age-group mode and missForest) collapse values onto the most common level. The distribution-preserving imputers (hot deck and MICE) are less accurate. Neither group improved prediction.
- Random forest is insensitive to the strategy. Complete case discards 88% of the data and performs worst.
- An AUC of about 0.64–0.65 is in line with published models on this dataset (Kakileti et al. 2020).

These results are preliminary. See `reports/progress_report.docx` for the plan for completion.

---

## Authors

- Amruta Hegde
- Hakim Mims
- Joey Matte - [@mattejoey](https://github.com/mattejoey)

---

## Acknowledgements and References

- Data collection and sharing was supported by the National Cancer Institute-funded Breast Cancer Surveillance Consortium (HHSN261201100031C). You can learn more about the BCSC at: <http://www.bcsc-research.org/>.
- Barlow WE, et al. Prospective breast cancer risk prediction model for women undergoing screening mammography. *J Natl Cancer Inst.* 2006;98(17):1204–1214.
- Kakileti ST, et al. Robust estimation of breast cancer incidence risk in presence of incomplete or inaccurate information. *Asian Pac J Cancer Prev.* 2020;21(8):2307–2313.
- Jerez JM, et al. Missing data imputation using statistical and machine learning methods in a real breast cancer problem. *Artif Intell Med.* 2010;50(2):105–115.
- Perez-Lebel A, et al. Benchmarking missing-values approaches for predictive models on health databases. *GigaScience.* 2022;11:giac013.
- Groenwold RHH, et al. Missing covariate data in clinical research: when and when not to use the missing-indicator method for analysis. *CMAJ.* 2012;184(11):1265–1269.
- Sperrin M, et al. Missing data should be handled differently for prediction than for description or causal explanation. *J Clin Epidemiol.* 2020;125:183–187.
- van Smeden M, et al. A cautionary note on the use of the missing indicator method for handling missing data in prediction research. *J Clin Epidemiol.* 2020;125:188–190.
- Andridge RR, Little RJA. A review of hot deck imputation for survey non-response. *Int Stat Rev.* 2010;78(1):40–64.
- Troyanskaya O, et al. Missing value estimation methods for DNA microarrays. *Bioinformatics.* 2001;17(6):520–525.
- van Buuren S, Groothuis-Oudshoorn K. mice: Multivariate Imputation by Chained Equations in R. *J Stat Softw.* 2011;45(3).
- Stekhoven DJ, Bühlmann P. MissForest—non-parametric missing value imputation for mixed-type data. *Bioinformatics.* 2012;28(1):112–118.
- Sterne JAC, et al. Multiple imputation for missing data in epidemiological and clinical research: potential and pitfalls. *BMJ.* 2009;338:b2393.
- Built with pandas, scikit-learn, statsmodels, matplotlib and seaborn.
