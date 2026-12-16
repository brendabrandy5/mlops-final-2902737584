import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from train import load_data, train_model


def test_data_shape():
    X, y = load_data()
    assert X.shape == (10000, 5), f"Expected (10000, 5), got {X.shape}"
    assert len(y) == 10000


def test_no_missing_values():
    X, y = load_data()
    assert X.isnull().sum().sum() == 0, "Features contain missing values"
    assert y.isnull().sum() == 0, "Target contain missing values"


def test_predictions_format():
    X, y = load_data()
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)

    assert len(preds) == len(X_test), "Prediction length mismatch"
    assert set(np.unique(preds)).issubset({0, 1}), f"Invalid classes found: {np.unique(preds)}"


def test_f1_threshold():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = train_model(X_train, y_train)
    preds = model.predict(X_test)
    f1 = f1_score(y_test, preds)

    assert f1 >= 0.70, f"F1 score {f1:.4f} is below 0.70 threshold"