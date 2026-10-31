# Does the Way We Handle Missing Risk Factors Change Breast Cancer Prediction? Comparing Imputation Methods and Models on the BCSC Risk Estimation Dataset

> DATA 5100 group project. Many risk factors in the Breast Cancer Surveillance Consortium (BCSC) data are recorded as "unknown", and only 12% of mammograms have every factor recorded. We compare ways of handling these unknown values, using simple models, for predicting a breast cancer diagnosis within one year of a screening mammogram.

---

## Project Overview

- **Research question:** How does the way we handle unknown values change how well simple models predict breast cancer?
- **Outcome (y):** `cancer`, meaning invasive breast cancer or DCIS diagnosed within one year of the mammogram (0.49% of mammograms).
- **Predictors (X):** 12 categorical risk factors: age group, menopausal status, breast density, race, Hispanic ethnicity, BMI, age at first birth, number of first-degree relatives with breast cancer, previous breast procedure, result of last mammogram, surgical menopause and hormone therapy.
- **Models:** logistic regression, random forest and gradient boosting, all weighted by `count`. Everything runs on a laptop or Google Colab.

### Missing-data strategies

| Strategy | Idea | Status |
|---|---|---|
| Unknown as its own category | "Unknown" is one more level of the variable | Done (initial) |
| Complete case | Drop any mammogram with an unknown value | Done (initial) |
| Mode | Fill in the most common known value | Done (initial) |
| Mode within age group | Most common value for women in the same age group | Done (initial) |
| Mode within age group + missing indicators | As above, plus a 0/1 "was unknown" flag | Planned |
| Random hot deck within age group | A random known value from the same age group | Planned |
| k-nearest neighbours | Vote of the most similar fully observed women | Planned |
| MICE | Chained regressions with several random imputations | Planned |
| missForest | Chained random forests | Planned |

Imputers are fitted on the training split only and never use the outcome.

---

## Project Structure

```
├── data/
│   ├── risk.txt                              # BCSC Risk Estimation dataset (aggregated; primary file)
│   └── risk_rand.txt                         # One randomly chosen mammogram per woman (sensitivity check)
├── code/
│   ├── group_project_code.ipynb              # Loading, labelling and exploratory data analysis
│   ├── imputation_methods.py                 # Data loading, simple imputers and model helpers
│   └── imputation_model_comparison.ipynb     # Initial modelling: 4 strategies x 3 models
├── reports/
│   ├── project_proposal.docx
│   ├── progress_report.docx
│   ├── initial_model_results.csv             # Validation ROC-AUC, 4 strategies x 3 models
│   ├── missingness_by_variable.csv
│   └── figures/                              # eda_*.png and initial_auc_by_strategy.png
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

Initial, untuned models scored on the validation split of `risk.txt` (597,859 mammograms, 2,871 cancers).

**Validation ROC-AUC**

| Strategy | Logistic regression | Random forest | Gradient boosting |
|---|---|---|---|
| Unknown as its own category | 0.640 | 0.630 | **0.642** |
| Mode | 0.634 | 0.633 | 0.638 |
| Mode within age group | 0.638 | 0.632 | 0.641 |
| *Complete case (scored on complete records only)* | 0.619 | 0.572 | 0.623 |

**Takeaways so far**
- AUCs of about 0.63–0.64 are close to published models on this dataset (about 0.64–0.65; Kakileti et al. 2020).
- Keeping "unknown" as its own category does as well as or slightly better than mode imputation.
- Complete case discards 88% of the data and performs worst.
- These are single runs without confidence intervals.

**Next:** add the planned imputation methods, evaluate with confidence intervals, PR-AUC and calibration, tune the tree models, and repeat on `risk_rand.txt`. See `reports/progress_report.docx` for the plan for completion.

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
- Built with pandas, scikit-learn, matplotlib and seaborn.
