"""
Downtime Cause Classifier.

Predicts WHY a downtime event is likely to occur (Mechanical Failure,
Material Shortage, Changeover, Operator Delay, Power Outage, Planned
Maintenance) based on shift context -- line, shift timing, day of week,
whether a changeover was scheduled, product type, operator count.

This predicts downtime CAUSE from operational CONTEXT (a classification
problem) -- distinct from the Industry 4.0 project's sensor-based
failure/RUL prediction (a regression/anomaly problem on machine vibration
& temperature signals).

Model: XGBoost multi-class classifier.
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib

DATA_DIR = "data/processed"


def load_data():
    df = pd.read_csv(f"{DATA_DIR}/shift_records.csv", parse_dates=["date"])
    return df[df["record_type"] == "downtime"].copy()


def train_downtime_cause_model():
    df = load_data()

    df["line_code"] = df["line"].astype("category").cat.codes
    df["shift_code"] = df["shift"].astype("category").cat.codes
    df["product_type_code"] = df["product_type"].astype("category").cat.codes
    df["changeover_occurred_int"] = df["changeover_occurred"].astype(int)
    df["is_weekend_int"] = df["is_weekend"].astype(int)
    df["is_monday_morning"] = ((df["day_of_week"] == 0) & (df["shift"] == "Morning")).astype(int)
    df["is_wednesday"] = (df["day_of_week"] == 2).astype(int)
    df["is_material_prone_line"] = (df["line"] == "Line-D (Spices)").astype(int)
    df["low_operator_night"] = ((df["shift"] == "Night") & (df["operator_count"] <= 5)).astype(int)

    feature_cols = [
        "line_code", "shift_code", "product_type_code", "changeover_occurred_int",
        "is_weekend_int", "day_of_week", "operator_count",
        "is_monday_morning", "is_wednesday", "is_material_prone_line", "low_operator_night",
    ]

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["downtime_cause"])
    X = df[feature_cols]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=250, max_depth=5, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        eval_metric="mlogloss", n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"Downtime cause classifier accuracy: {acc:.3f}")
    print(f"(Random-guess baseline for {len(label_encoder.classes_)} classes: {1/len(label_encoder.classes_):.3f})")
    print(f"\nClassification report:")
    print(classification_report(y_test, preds, target_names=label_encoder.classes_))

    joblib.dump(model, f"{DATA_DIR}/downtime_cause_model.pkl")
    joblib.dump(label_encoder, f"{DATA_DIR}/downtime_cause_label_encoder.pkl")
    joblib.dump(feature_cols, f"{DATA_DIR}/downtime_cause_features.pkl")

    df["predicted_cause"] = label_encoder.inverse_transform(model.predict(X))
    proba = model.predict_proba(X)
    df["prediction_confidence"] = proba.max(axis=1)
    df.to_csv(f"{DATA_DIR}/downtime_scored.csv", index=False)

    return model, label_encoder, acc


if __name__ == "__main__":
    train_downtime_cause_model()
