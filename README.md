# Feature Engineering for 30-Day Hospital Readmission Prediction

**Author:** Angel Naranjo
**Course:** DDS7255: Advanced Research Design in Data Science, National University

## Project Overview

This project predicts whether a patient with diabetes will be readmitted to the hospital within 30 days. It measures how each feature-engineering step changes a logistic regression model, and it reports calibration and fairness as well as accuracy.

**Research questions**

- **RQ1:** To what extent does the feature-engineering pipeline improve F1 over the original features?
- **RQ2:** To what extent does the Synthetic Minority Oversampling Technique (SMOTE) change recall, precision, and calibration?

This is a course project. The model is **not** suitable for clinical use.

## Dataset Information

| Item | Detail |
|---|---|
| Name | Diabetes 130-US Hospitals for Years 1999-2008 |
| Source | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), https://doi.org/10.24432/C5230J |
| Original study | Strack et al. (2014), https://doi.org/10.1155/2014/781670 |
| Size | 101,766 hospital stays, 71,518 patients, 50 columns |
| Outcome | Readmitted within 30 days (`<30`) or not |
| License | Creative Commons Attribution 4.0 (CC BY 4.0) |
| Privacy | De-identified public data |

The analytic sample has 69,987 patients. The exclusions run **in this order**, because a different order gives a different sample:

1. Remove 3 stays with unknown gender.
2. Remove stays that ended in death or hospice care.
3. Keep each patient's first remaining stay, so no patient appears in more than one split.

The files in `data/processed/` are modified from the original: rows were filtered, the identifiers were removed, and the data were split 60/20/20 into training, validation, and test sets.

## CRISP-DM Process

Each phase of the Cross-Industry Standard Process for Data Mining (CRISP-DM) has its own script.

| Phase | Script | What it does |
|---|---|---|
| 1. Business Understanding | `01_business_understanding.py` | Records the problem, questions, and success criteria |
| 2. Data Understanding | `02_data_understanding.py` | Summarizes the data, missing values, and patterns |
| 3. Data Preparation | `03_data_preparation.py` | Applies the exclusions and splits the data |
| 4. Modeling | `04_modeling.py` | Adds one feature-engineering step at a time, using the validation set |
| 5. Evaluation | `05_evaluation.py` | Tests performance, calibration, and fairness on the test set |
| 6. Deployment | `06_deployment.py` | Demonstrates scoring new patients with the saved models |

`common.py` holds the shared functions. Imputation, encoding, scaling, feature selection, and SMOTE are all fitted on training data only, which prevents data leakage.

## Repository Structure

```
data/
  raw/              # Original dataset and ID descriptions
  processed/        # Training, validation, and test sets
scripts/            # One Python script per CRISP-DM phase, common.py, and run_all.py
notebooks/          # Walkthrough notebook that shows and explains the results
outputs/
  figures/          # Charts
  tables/           # Metrics and test results
  models/           # Saved models
README.md           # Documentation
requirements.txt    # Required libraries and versions
LICENSE             # MIT License (code only)
```

## How to Run the Project

You need Python 3.12 or newer. The project was tested with Python 3.13 on Linux.

**1. Get the files.** Select **Code > Download ZIP** on this page and unzip it, or clone the repository with Git. Then open a terminal in the project folder.

**2. Create an environment and install the dependencies.**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Run every phase in order.** This takes about 2 minutes.

```bash
python scripts/run_all.py
```

You can also run one phase at a time, in number order:

```bash
python scripts/03_data_preparation.py
```

**4. Open the walkthrough notebook.**

```bash
jupyter notebook notebooks/readmission_walkthrough.ipynb
```

**5. Score example patients (optional).**

```bash
python scripts/06_deployment.py --input data/processed/test.csv --rows 10
```

## Dependencies

| Library | Purpose |
|---|---|
| numpy, pandas, scipy | Data handling |
| scikit-learn | Preprocessing, models, and metrics |
| imbalanced-learn | SMOTE and leakage-safe pipelines |
| matplotlib, seaborn | Charts |
| joblib | Saving models |
| notebook, nbconvert, ipykernel | Running the notebook |

Exact versions of the analysis libraries are in `requirements.txt`.

## Results and Insights

Test set: 13,998 patients, of whom 1,257 (9.0%) were readmitted within 30 days.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Brier |
|---|---|---|---|---|---|---|
| Baseline (original features) | .910 | .250 | .002 | .005 | .619 | .080 |
| Engineered, no SMOTE | .910 | .200 | .002 | .003 | .637 | .080 |
| Engineered with SMOTE | .660 | .136 | .520 | .216 | .637 | .232 |

A lower Brier score is better. Giving every patient the same average risk scores .082.

- **Accuracy is misleading.** The baseline reaches 91% accuracy but finds only 3 of 1,257 readmitted patients.
- **Feature engineering improved ranking modestly.** ROC-AUC rose by .018, 95% CI [.007, .029].
- **SMOTE raised recall but damaged calibration.** The average predicted risk became 47%, while the true rate is 9%.
- **The final model flags many patients.** About 7 patients are flagged for each one who is actually readmitted.
- **Recall is not equal across groups.** Black and White patients had the same readmission rate (9.0%), but the model found 43.5% of readmitted Black patients and 54.0% of readmitted White patients. It found 23.5% of readmitted patients under 50 and 68.8% of those aged 70 and over.

![Recall by group](outputs/figures/05_recall_by_group.png)

**Limitations.** The data are from 1999-2008, only one model type was used, and there was no external validation. The Asian, Hispanic, and Other race groups had fewer than 100 readmissions in the test set, so their results are not reliable.

## Reproducibility

- Every random step uses the seed 42.
- Library versions are pinned, and the raw data are included.
- An earlier run of this analysis gave 4,154 false positives for the final model, and the current version gives 4,151. All metrics match when rounded to two decimals. Small numerical differences like this can occur between computing environments.

## License

The code is released under the MIT License (see `LICENSE`). The dataset is **not** covered by that license. It remains under CC BY 4.0 and must be credited to its creators.

## References

Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. *BioMed Research International, 2014*, Article 781670. https://doi.org/10.1155/2014/781670
