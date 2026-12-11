# Does the Way We Handle Missing Risk Factors Change Breast Cancer Prediction? Comparing Imputation Methods and Models on the BCSC Risk Estimation Dataset

> DATA 5100 group project. Many risk factors in the Breast Cancer Surveillance Consortium (BCSC) data are recorded as "unknown", and only 12% of mammograms have every factor recorded. We compare ways of handling these unknown values, using simple models, for predicting a breast cancer diagnosis within one year of a screening mammogram.

**Final report:** [final_report.pdf](reports/final_report.pdf) ([Word version](reports/final_report.docx)) | **Slides:** [final_presentation.pdf](reports/final_presentation.pdf) ([PowerPoint version](reports/final_presentation.pptx))

---

## Project Overview

- **Research question:** How does the way we handle unknown values change how well simple models predict breast cancer?
- **Outcome (y):** `cancer`, meaning invasive breast cancer or DCIS diagnosed within one year of the mammogram (0.49% of mammograms).
- **Predictors (X):** 12 categorical risk factors: age group, menopausal status, breast density, race, Hispanic ethnicity, BMI, age at first birth, number of first-degree relatives with breast cancer, previous breast procedure, result of last mammogram, surgical menopause and hormone therapy.
- **Models:** logistic regression, random forest and gradient boosting, all weighted by `count`. Everything runs on a laptop or Google Colab.

### Missing-data strategies

| Strategy | Idea |
|---|---|
| Unknown as its own category | "Unknown" is one more level of the variable |
| Complete case | Train only on mammograms with no unknowns |
| Mode | Fill in the most common known value |
| Mode within age group | Most common value for women in the same age group |
| Mode + missing indicators | Mode, plus a 0/1 "was unknown" flag per variable |
| Random hot deck | A random known value, drawn from the weighted distribution |
| Random hot deck within age group | A random known value from the same age group |

Imputers are fitted on the training split only and never use the outcome. Every strategy is scored on the same validation mammograms.

---

## Project Structure

```
├── data/
│   ├── risk.txt                              # BCSC Risk Estimation dataset (aggregated; primary file)
│   └── risk_rand.txt                         # One randomly chosen mammogram per woman (not used in the models)
├── code/
│   ├── 01_exploratory_data_analysis.ipynb    # Loading, labelling and exploratory data analysis
│   ├── imputation_methods.py                 # Data loading, imputers and model helpers
│   └── 02_analysis.ipynb                     # Final analysis: 7 strategies x 3 models, CIs, missingness, imputation accuracy
├── reports/
│   ├── project_proposal.docx
│   ├── progress_report.docx
│   ├── final_report.docx
│   ├── final_report.pdf                      # Same report as a PDF (viewable on GitHub)
│   ├── final_presentation.pptx
│   ├── final_presentation.pdf                # Same slides as a PDF (viewable on GitHub)
│   ├── *.csv                                 # Result tables written by the notebooks
│   └── figures/                              # eda_*.png (EDA) and the final analysis figures
├── requirements.txt
└── README.md
```

---

## Data

- **Source:** Breast Cancer Surveillance Consortium (BCSC), *Risk Estimation Dataset*. Documentation and data dictionary (W. Barlow, August 2006): <https://www.bcsc-research.org/index.php/datasets/rfdataset/dataset>
- **Description:** 2,392,998 screening mammograms from 1996–2002 for women aged 35–84 with no prior breast cancer. The files are space-delimited and have no header. Each row is a unique combination of risk factors, and `count` gives the number of mammograms with that combination, so every analysis is weighted by `count`.
  - `risk.txt`: 280,660 rows covering 2,392,998 mammograms and 11,638 cancers. This is our primary file.
  - `risk_rand.txt`: 181,903 rows covering 1,007,660 women and 7,319 cancers. We only compared it with `risk.txt` in the EDA; rerunning the models on it is future work. Do not merge it with `risk.txt`, because the same women appear in both files.
  - Columns: `menopaus agegrp density race hispanic bmi agefirst nrelbc brstproc lastmamm surgmeno hrt invasive cancer training count`
  - The code `9` means unknown, except for `agegrp`, where 9 means ages 75–79. `surgmeno` and `hrt` only apply to postmenopausal women, so we recode them to `8` ("not applicable") for all other women. This value is structural and is never imputed.
  - `training` is the BCSC's own 75% training / 25% validation split, which we use as provided.

---

## How to Run

```bash
pip install -r requirements.txt
cd code            # paths are relative to ../data
jupyter nbconvert --to notebook --execute --inplace 01_exploratory_data_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_analysis.ipynb
```

**On Google Colab:** run `!git clone <repo url>` and then `%cd DATA5100_group_project/code`, so that `imputation_methods.py` can be imported and `../data` resolves.

---

## Results

Untuned models scored on the validation split of `risk.txt` (597,859 mammograms, 2,871 cancers). Full tables, 95% bootstrap CIs and the written summary are in `code/02_analysis.ipynb`.

**Validation ROC-AUC**

| Strategy | Logistic regression | Random forest | Gradient boosting |
|---|---|---|---|
| Unknown as its own category | 0.640 | 0.630 | **0.642** |
| Complete case | 0.625 | 0.582 | 0.622 |
| Mode | 0.634 | 0.633 | 0.638 |
| Mode within age group | 0.638 | 0.632 | 0.641 |
| Mode + missing indicators | 0.638 | 0.629 | **0.642** |
| Random hot deck | 0.627 | 0.610 | 0.629 |
| Random hot deck within age group | 0.626 | 0.606 | 0.625 |

**Key findings**
- Keeping "unknown" as its own category is best or tied for every model; no strategy beats it significantly.
- Complete case and random hot deck are significantly worse (paired bootstrap).
- Missingness is informative: after adjustment, an unknown breast density, menopausal status, last mammogram, hormone therapy or previous procedure is linked to higher cancer odds (OR 1.11–1.39).
- Better imputation accuracy does not mean better prediction: mode within age group recovers hidden values best, while hot deck keeps distributions but predicts worst.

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
- van Buuren S, Groothuis-Oudshoorn K. mice: Multivariate Imputation by Chained Equations in R. *J Stat Softw.* 2011;45(3).
- Stekhoven DJ, Bühlmann P. MissForest—non-parametric missing value imputation for mixed-type data. *Bioinformatics.* 2012;28(1):112–118.
- Built with pandas, scikit-learn, matplotlib and seaborn.
