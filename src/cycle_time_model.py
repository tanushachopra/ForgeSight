"""
Cycle Time Predictor.

Predicts cycle time (minutes per 100 units) for a shift based on operational
factors: operator count, shift timing, product type complexity, whether a
changeover occurred. This is the "Performance" side of OEE -- helps answer
"what conditions produce the fastest/slowest cycle times" for the JD's
"10-15% cycle time reduction through lean initiatives" deliverable.

Model: XGBoost regression.
"""

import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

DATA_DIR = "data/processed"


def load_data():
    oee_df = pd.read_csv(f"{DATA_DIR}/oee_shift_data.csv", parse_dates=["date"])
    return oee_df[oee_df["actual_output_units"] > 0].copy()


def train_cycle_time_model():
    df = load_data()

    df["cycle_time_per_100"] = (df["run_time_minutes"] / df["actual_output_units"]) * 100
    df = df[df["cycle_time_per_100"].notna() & np.isfinite(df["cycle_time_per_100"])]

    df["line_code"] = df["line"].astype("category").cat.codes
    df["shift_code"] = df["shift"].astype("category").cat.codes
    df["product_type_code"] = df["product_type"].astype("category").cat.codes
    df["changeover_occurred_int"] = df["changeover_occurred"].astype(int)
    df["day_of_week"] = df["date"].dt.dayofweek

    feature_cols = [
        "line_code", "shift_code", "product_type_code", "changeover_occurred_int",
        "operator_count", "day_of_week",
    ]
    target_col = "cycle_time_per_100"

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = XGBRegressor(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    mean_actual = y_test.mean()

    print(f"Cycle time model -> MAE: {mae:.3f} min/100 units (avg actual: {mean_actual:.3f})")
    print(f"MAE as % of average: {100*mae/mean_actual:.1f}%")
    print(f"R2: {r2:.3f}")

    joblib.dump(model, f"{DATA_DIR}/cycle_time_model.pkl")
    joblib.dump(feature_cols, f"{DATA_DIR}/cycle_time_features.pkl")

    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(f"\nFeature importance:\n{importance}")

    df["predicted_cycle_time"] = model.predict(X)
    df.to_csv(f"{DATA_DIR}/cycle_time_scored.csv", index=False)

    return model, feature_cols, {"mae": mae, "r2": r2}


if __name__ == "__main__":
    train_cycle_time_model()
