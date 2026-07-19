# Phishing Website Detection using Logistic Regression

A transparent and reproducible machine-learning study that classifies websites
as **phishing** or **legitimate** using Logistic Regression on the Hannousse &
Yahiouche (2021) benchmark dataset.

This project was developed for the **Research Methods (EM08DS)** course at
Emirates Aviation University.

## Motivation

Many published phishing-detection studies report very high accuracy (often
around 99%). Such figures can be misleading when they are produced by **data
leakage** or **class imbalance** rather than genuine learning. This project
does not try to beat those numbers with a more complex model. Instead, it uses
a **simple, interpretable Logistic Regression** and focuses on a **rigorous and
transparent evaluation process**:

1. Check the **class balance** of the data.
2. Check for **data leakage** (duplicate rows and features that are almost
   perfectly correlated with the label) before training.
3. Report **precision, recall and F1-score alongside accuracy**, because
   accuracy alone is not enough in a security setting where a missed phishing
   site is costly.

## Research question

*Can a simple, interpretable Logistic Regression model, evaluated under a
transparent process that controls for data leakage and class imbalance, achieve
reliable phishing-website detection while making its decision factors visible?*

## Dataset

- **Source:** Hannousse & Yahiouche (2021), Mendeley Data,
  DOI [10.17632/c2gw7fy2j4.3](https://doi.org/10.17632/c2gw7fy2j4.3)
- **Size:** 11,430 URLs, 87 features, balanced 50/50
- See [`data/README.md`](data/README.md) for full documentation.

## Method

1. Drop the `url` identifier column and encode the label.
2. Report class balance and run the leakage checks.
3. Remove 174 exact duplicate rows.
4. Split 80% train / 20% test (stratified, `random_state=42`).
5. Standardise features and fit Logistic Regression inside a scikit-learn
   `Pipeline`.
6. Validate with 5-fold cross-validation on the training set.
7. Evaluate on the held-out test set and save figures.

## Results

Held-out test set (2,252 samples after deduplication):

| Metric | Score |
|--------|-------|
| Accuracy | 0.941 |
| Precision | 0.940 |
| Recall | 0.940 |
| F1-score | 0.940 |
| ROC-AUC | 0.981 |

The realistic ~94% result (rather than an inflated 99%) is consistent with the
project's aim of honest evaluation. Full numbers are saved to
`results/metrics.json`, and figures to `results/figures/`.

## Project structure

```
phishing-detection-ml/
├── data/
│   ├── raw/dataset_hannousse.csv   # the dataset
│   └── README.md                   # data documentation
├── src/
│   └── train.py                    # full training + evaluation pipeline
├── results/
│   ├── figures/                    # confusion matrix, feature weights
│   └── metrics.json                # saved metrics
├── requirements.txt
├── LICENSE
└── README.md
```

## How to run

```bash
# 1. (optional) create a virtual environment
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 2. install dependencies
pip install -r requirements.txt

# 3. run the pipeline
python src/train.py
```

The script prints the class-balance and leakage checks, the cross-validation
score, and the final test metrics, then writes results and figures.

## Reproducibility

All randomness is fixed with `random_state=42`, so the same results are
produced on every run.

## Author

**Mashael Yusuf AlShuail** — Emirates Aviation University

## Citation

If you use this work, please cite the dataset:

> Hannousse, A., & Yahiouche, S. (2021). Towards benchmark datasets for machine
> learning based website phishing detection: An experimental study.
> *Engineering Applications of Artificial Intelligence, 104*, 104347.

## Licence

Released under the [MIT License](LICENSE).
