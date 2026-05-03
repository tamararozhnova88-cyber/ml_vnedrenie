from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "UCI_Credit_Card.csv"
TARGET = "default.payment.next.month"
FEATURE_COLUMNS = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


def evaluate_model(name, model, x_test, y_test):
    pred = model.predict(x_test)
    proba = model.predict_proba(x_test)[:, 1]
    return {
        "model": name,
        "f1_default_class": f1_score(y_test, pred),
        "precision_default_class": precision_score(y_test, pred),
        "recall_default_class": recall_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "classification_report": classification_report(y_test, pred, output_dict=True),
    }


def main():
    df = pd.read_csv(DATA_PATH)
    x = df[FEATURE_COLUMNS]
    y = df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    v1 = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    v2 = RandomForestClassifier(
        n_estimators=120,
        max_depth=8,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    v1.fit(x_train, y_train)
    v2.fit(x_train, y_train)

    metrics = [
        evaluate_model("v1_logistic_regression", v1, x_test, y_test),
        evaluate_model("v2_random_forest", v2, x_test, y_test),
    ]

    joblib.dump(v1, BASE_DIR / "models" / "model_v1.joblib")
    joblib.dump(v2, BASE_DIR / "models" / "model_v2.joblib")
    (BASE_DIR / "models" / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    example = x_test.iloc[0].to_dict()
    (BASE_DIR / "models" / "example_request.json").write_text(json.dumps(example, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
