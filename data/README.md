# Data

This project uses the **Breast Cancer Wisconsin (Diagnostic)** dataset,
bundled directly with `scikit-learn` (`sklearn.datasets.load_breast_cancer`).
No external download is required.

- `raw/` — a CSV snapshot of the dataset as loaded from scikit-learn,
  generated automatically the first time the pipeline runs.
- `processed/` — the cleaned/encoded dataset (target encoded, diagnosis
  column added) used for modeling.

Both folders are populated automatically by running:

```bash
python main.py
```
