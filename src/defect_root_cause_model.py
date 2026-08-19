"""
Defect Root Cause Classifier -- reads free-text defect descriptions from the
shop floor and classifies the likely root cause: Manufacturing Defect,
Material Issue, Machine Calibration, or Operator Error.

Directly supports the JD's CAPA (Corrective and Preventive Action)
requirement -- automating root-cause categorization instead of manual
tagging speeds up the CAPA process.

Model: TF-IDF + Logistic Regression (text classification).
"""

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

DATA_DIR = "data/processed"


def train_defect_root_cause_model():
    df = pd.read_csv(f"{DATA_DIR}/defect_records.csv")

    X = df["defect_description"]
    y = df["root_cause_category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(max_features=400, ngram_range=(1, 2), stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)
    acc = accuracy_score(y_test, preds)

    print(f"Defect root cause classifier accuracy: {acc:.3f}")
    print(f"(Random-guess baseline for 4 classes: 0.250)")
    print(f"\nClassification report:\n{classification_report(y_test, preds)}")

    joblib.dump(model, f"{DATA_DIR}/defect_root_cause_model.pkl")
    joblib.dump(vectorizer, f"{DATA_DIR}/defect_root_cause_vectorizer.pkl")

    all_vec = vectorizer.transform(df["defect_description"])
    df["predicted_root_cause"] = model.predict(all_vec)
    df.to_csv(f"{DATA_DIR}/defect_records.csv", index=False)

    return model, vectorizer, acc


if __name__ == "__main__":
    train_defect_root_cause_model()
