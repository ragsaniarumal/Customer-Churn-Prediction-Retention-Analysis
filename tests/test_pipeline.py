import numpy as np
import pandas as pd

from src.churn_pipeline import prepare_xy, retention_capture, best_f1_threshold


def test_prepare_xy_binary_text_target():
    df = pd.DataFrame({
        "customerID": ["a", "b", "c", "d"],
        "tenure": [1, 20, 4, 50],
        "contract": ["month", "year", "month", "two-year"],
        "Churn": ["Yes", "No", "Yes", "No"],
    })
    X, y, ids = prepare_xy(df)
    assert list(y) == [1, 0, 1, 0]
    assert "customerID" not in X.columns
    assert list(ids) == ["a", "b", "c", "d"]


def test_retention_capture_top_risk():
    out = retention_capture([1, 0, 1, 0, 0], [0.9, 0.1, 0.8, 0.2, 0.3], budget_fraction=0.4)
    assert out["customers_contacted"] == 2
    assert out["churners_captured"] == 2
    assert out["capture_rate"] == 1.0


def test_best_f1_threshold_is_probability():
    threshold = best_f1_threshold(pd.Series([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9]))
    assert 0.0 <= threshold <= 1.0
