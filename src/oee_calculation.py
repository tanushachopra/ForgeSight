"""
OEE (Overall Equipment Effectiveness) calculation module.

Standard formula: OEE = Availability x Performance x Quality

Availability = Run Time / Planned Production Time
Performance  = (Actual Output x Ideal Cycle Time) / Run Time
Quality      = Good Units / Total Units Produced

This is classical industrial engineering math (not ML) -- exactly what the
JD asks for under "Support OEE improvements through loss analysis."
"""

import pandas as pd
import numpy as np

DATA_DIR = "data/processed"
IDEAL_RATE_PER_MIN = 12


def load_data():
    return pd.read_csv(f"{DATA_DIR}/shift_records.csv", parse_dates=["date"])


def calculate_oee(df):
    agg = df.groupby(
        ["shift_id", "date", "line", "shift", "product_type", "changeover_occurred", "operator_count"]
    ).agg(
        planned_minutes=("planned_minutes", "first"),
        total_downtime_minutes=("downtime_minutes", "sum"),
        actual_output_units=("actual_output_units", "first"),
        good_units=("good_units", "first"),
        defective_units=("defective_units", "first"),
    ).reset_index()

    agg["run_time_minutes"] = agg["planned_minutes"] - agg["total_downtime_minutes"]
    agg["run_time_minutes"] = agg["run_time_minutes"].clip(lower=1)

    agg["availability"] = (agg["run_time_minutes"] / agg["planned_minutes"]).clip(0, 1)

    ideal_output_at_run_time = agg["run_time_minutes"] * IDEAL_RATE_PER_MIN
    agg["performance"] = (agg["actual_output_units"] / ideal_output_at_run_time.clip(lower=1)).clip(0, 1)

    total_units = (agg["good_units"] + agg["defective_units"]).clip(lower=1)
    agg["quality"] = (agg["good_units"] / total_units).clip(0, 1)

    agg["oee"] = agg["availability"] * agg["performance"] * agg["quality"]

    agg["availability_loss_units"] = (1 - agg["availability"]) * agg["planned_minutes"] * IDEAL_RATE_PER_MIN
    agg["performance_loss_units"] = ideal_output_at_run_time - agg["actual_output_units"]
    agg["quality_loss_units"] = agg["defective_units"]

    agg[["availability_loss_units", "performance_loss_units", "quality_loss_units"]] = agg[
        ["availability_loss_units", "performance_loss_units", "quality_loss_units"]
    ].clip(lower=0)

    return agg


def build_oee_dataset():
    df = load_data()
    oee_df = calculate_oee(df)
    oee_df.to_csv(f"{DATA_DIR}/oee_shift_data.csv", index=False)

    print(f"Saved oee_shift_data.csv -> {oee_df.shape[0]} rows")
    print(f"\nOverall plant OEE: {oee_df['oee'].mean()*100:.1f}%")
    print(f"  Availability: {oee_df['availability'].mean()*100:.1f}%")
    print(f"  Performance:  {oee_df['performance'].mean()*100:.1f}%")
    print(f"  Quality:      {oee_df['quality'].mean()*100:.1f}%")
    print(f"\nOEE by line:")
    print((oee_df.groupby("line")["oee"].mean() * 100).round(1))

    return oee_df


if __name__ == "__main__":
    build_oee_dataset()
