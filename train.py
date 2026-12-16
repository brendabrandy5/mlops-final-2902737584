import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

FEATURE_COLUMNS = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}


def load_data(filepath: str = "data/ai4i2020.csv"):
    df = pd.read_csv(filepath)
    df = df.rename(columns=FEATURE_COLUMNS)
    X = df[list(FEATURE_COLUMNS.values())]
    y = df["Machine failure"]
    return X, y


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=10,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = train_model(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_score": float(f1_score(y_test, y_pred)),
    }

    joblib.dump(model, "model.joblib")
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print("Saved model.joblib and metrics.json:", metrics)


if __name__ == "__main__":
    main()