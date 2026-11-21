# BCSC project — additional model evaluation

This folder contains a reproducible contribution for precision–recall curves, average precision, confidence intervals, and an additional age-group random hot-deck imputation comparison.

## Files

- `BCSC_Model_Evaluation.ipynb` — readable notebook with analysis, figures, and results
- `BCSC_Project_Data.zip` — compressed copy of `risk.txt` plus `imputation_methods.py` required to run the notebook

## Running locally

Download/clone both files **into the same folder**, open `BCSC_Model_Evaluation.ipynb` in Jupyter, and run all cells. The first code cell extracts the data and helper automatically. Python packages needed: numpy, pandas, scikit-learn, matplotlib (standard Colab packages).

## Running in Google Colab

1. From the GitHub repository open `BCSC_Model_Evaluation.ipynb` in Colab.
2. Download `BCSC_Project_Data.zip` from that repository onto your computer.
3. In Colab choose **Runtime > Run all**.
4. When the upload prompt appears, select `BCSC_Project_Data.zip`.
5. The notebook will extract its dependencies and regenerate the outputs automatically.

**Why the extra ZIP?** The repository is private; Google Colab cannot fetch files from it anonymously. Putting the entire dataset inside the notebook created a 1.4-million-character code cell, which is very difficult to review. With one small companion ZIP, the notebook remains readable and reproducible without asking for GitHub tokens or making the private repository public.

## Results

The notebook uses the original group-defined train/validation split and `count` frequency weights, then recreates metric tables and plots in an `outputs/` folder. The confidence intervals are approximate and do not adjust for potential repeated mammograms from the same woman.
