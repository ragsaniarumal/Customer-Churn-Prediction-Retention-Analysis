# Data

The analysis uses the **Iranian Churn** dataset from the UCI Machine Learning Repository (dataset ID 563).

The dataset contains 3,150 telecom customers and 13 predictive attributes aggregated over the first nine months of a 12-month observation period. The churn label records customer status at the end of the 12 months, leaving a three-month planning gap.

The source dataset is licensed under **CC BY 4.0**. Run:

```bash
python scripts/download_data.py
```

to fetch the data through the official `ucimlrepo` client and write `data/raw/customer_churn.csv`.

Dataset citation:

> Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. https://doi.org/10.24432/C5JW3Z
