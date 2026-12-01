"""Kiểm thử tích hợp Phần C1, đối chiếu với scikit-learn."""

import pytest

from integration.pipeline import run_mini_pipeline


@pytest.mark.skip(reason="TODO (Phần C1): Bỏ skip sau khi hoàn thành integration/pipeline.py")
def test_integration_pipeline_matches_sklearn():
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    X, y = make_classification(
        n_samples=200, n_features=6, n_informative=4, random_state=42
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)
    res = run_mini_pipeline(X_tr, y_tr, X_te, y_te, n_components=3)
    assert res["test_accuracy"] > 0.75
    lo, hi = res["accuracy_ci_95"]
    assert 0.0 <= lo <= res["test_accuracy"] <= hi <= 1.0
