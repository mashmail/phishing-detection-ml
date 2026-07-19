# Data Documentation

## Source

**Dataset:** Web page phishing detection dataset
**Authors:** Abdelhakim Hannousse and Salima Yahiouche (2021)
**Published on:** Mendeley Data
**DOI:** [10.17632/c2gw7fy2j4.3](https://doi.org/10.17632/c2gw7fy2j4.3)
**Associated paper:** Hannousse, A., & Yahiouche, S. (2021). Towards benchmark
datasets for machine learning based website phishing detection: An experimental
study. *Engineering Applications of Artificial Intelligence, 104*, 104347.

## File

- `raw/dataset_hannousse.csv`

## Description

The dataset contains **11,430 URLs** described by **87 features** plus a target
label. It is deliberately **balanced**: exactly 50% phishing and 50% legitimate
URLs (5,715 each).

The 87 features fall into three groups:

| Group | Count | Examples |
|-------|-------|----------|
| URL structure and syntax | 56 | `length_url`, `nb_dots`, `nb_hyphens`, `nb_at` |
| Page content | 24 | `nb_hyperlinks`, `domain_in_title`, `phish_hints` |
| External services | 7 | `google_index`, `page_rank`, `web_traffic` |

## Columns

- `url` — the raw URL (identifier only; dropped before training).
- 87 numeric feature columns.
- `status` — the target label: `legitimate` or `phishing`.

## Preprocessing applied in this project

1. The `url` column is dropped (it is an identifier, not a predictive feature).
2. The `status` label is encoded: `legitimate` = 0, `phishing` = 1.
3. **174 exact duplicate rows are removed** to prevent the same record from
   appearing in both the training and test sets (data-leakage prevention).
4. Six constant (zero-variance) features are reported: they carry no
   information but are retained; the scaler and model handle them safely.

## Licence and access

The dataset is publicly available on Mendeley Data under a Creative Commons
licence and may be freely used for research. No personal or identifying
information about individuals is contained in the data; all records describe
website features only.
