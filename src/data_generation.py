"""
Data generation for the OEE & Production Excellence Intelligence Platform.

Generates realistic synthetic shift-level production data for an FMCG-style
manufacturing plant (multiple lines/machines, shifts, downtime events with
causes, defect events with descriptions) -- built with deliberate realistic
correlations (e.g., changeover-flagged shifts have more changeover-caused
downtime; certain shifts/days have more material-shortage downtime) so the
ML models trained on this data have genuine, learnable signal.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

DATA_DIR = "data/processed"
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2025, 12, 31)

LINES = ["Line-A (Biscuits)", "Line-B (Snacks)", "Line-C (Noodles)", "Line-D (Spices)", "Line-E (Confectionery)"]
SHIFTS = ["Morning", "Afternoon", "Night"]
PRODUCT_TYPES = ["Standard SKU", "Premium SKU", "New Launch SKU"]

DOWNTIME_CAUSES = [
    "Mechanical Failure", "Material Shortage", "Changeover", "Operator Delay",
    "Power Outage", "Planned Maintenance",
]

DEFECT_ROOT_CAUSES = ["Manufacturing Defect", "Material Issue", "Machine Calibration", "Operator Error"]

DEFECT_PHRASES = {
    "Manufacturing Defect": [
        "product seal found broken straight off the line",
        "packaging defect visible right after sealing station",
        "weight variance detected immediately after filling",
    ],
    "Material Issue": [
        "raw material batch showed inconsistent quality",
        "packaging film had inconsistent thickness from supplier",
        "ingredient moisture content out of specification",
    ],
    "Machine Calibration": [
        "filling machine calibration drifted from target weight",
        "sealing temperature was not within calibrated range",
        "cutting machine blade alignment was off from setting",
    ],
    "Operator Error": [
        "wrong recipe parameters entered for this batch",
        "changeover settings not reset correctly before run",
        "incorrect packaging material loaded for this SKU",
    ],
}


def generate_shift_records():
    rows = []
    shift_id = 1
    current_date = START_DATE

    while current_date <= END_DATE:
        for line in LINES:
            for shift in SHIFTS:
                day_of_week = current_date.weekday()
                is_weekend = day_of_week >= 5
                product_type = np.random.choice(PRODUCT_TYPES, p=[0.65, 0.25, 0.10])
                changeover_occurred = np.random.random() < (0.35 if product_type == "New Launch SKU" else 0.15)
                operator_count = np.random.choice([4, 5, 6, 7, 8], p=[0.1, 0.2, 0.35, 0.25, 0.1])

                planned_minutes = 480  # 8-hour shift

                # --- Downtime generation (Availability loss) ---
                # Deliberately realistic, learnable patterns (mirrors real plant behavior):
                #   - Changeover downtime almost always coincides with a scheduled changeover
                #   - Material Shortage clusters on weekends (delivery gaps) and on Line-D (spices,
                #     which has longer raw-material lead times in real FMCG plants)
                #   - Operator Delay clusters on Night shift with lower operator counts
                #   - Planned Maintenance follows a fixed weekly schedule per line (Monday mornings)
                #   - Power Outage clusters on a specific weekday (grid maintenance day - Wednesday)
                #   - Mechanical Failure is the semi-random "catch-all" baseline
                downtime_events = []

                is_monday_morning = (day_of_week == 0 and shift == "Morning")
                is_wednesday = (day_of_week == 2)
                is_material_prone_line = line == "Line-D (Spices)"

                n_events = np.random.poisson(1.8)
                for _ in range(n_events):
                    roll = np.random.random()
                    if changeover_occurred and roll < 0.55:
                        cause = "Changeover"
                        duration = np.random.uniform(20, 45)
                    elif is_monday_morning and roll < 0.70:
                        cause = "Planned Maintenance"
                        duration = np.random.uniform(30, 60)
                    elif is_wednesday and np.random.random() < 0.35:
                        cause = "Power Outage"
                        duration = np.random.uniform(10, 35)
                    elif (is_weekend or is_material_prone_line) and np.random.random() < 0.45:
                        cause = "Material Shortage"
                        duration = np.random.uniform(15, 60)
                    elif shift == "Night" and operator_count <= 5 and np.random.random() < 0.5:
                        cause = "Operator Delay"
                        duration = np.random.uniform(5, 20)
                    else:
                        cause = "Mechanical Failure"
                        duration = np.random.uniform(5, 40)
                    downtime_events.append((cause, duration))

                total_downtime = sum(d for _, d in downtime_events)
                total_downtime = min(total_downtime, planned_minutes * 0.6)  # cap for realism
                run_time = planned_minutes - total_downtime

                # --- Performance (ideal cycle time vs actual) ---
                ideal_rate_per_min = 12  # units/min at ideal cycle time
                operator_efficiency = 0.85 + (operator_count - 4) * 0.02 + np.random.normal(0, 0.03)
                complexity_penalty = {"Standard SKU": 1.0, "Premium SKU": 0.93, "New Launch SKU": 0.80}[product_type]
                performance_factor = np.clip(operator_efficiency * complexity_penalty, 0.4, 1.0)

                actual_output = run_time * ideal_rate_per_min * performance_factor
                actual_output = max(0, round(actual_output))

                # --- Quality (defects) ---
                base_defect_rate = 0.012
                defect_rate = base_defect_rate * (1.4 if product_type == "New Launch SKU" else 1.0)
                defect_rate *= (1.2 if changeover_occurred else 1.0)
                defect_rate = np.clip(defect_rate + np.random.normal(0, 0.003), 0.001, 0.08)
                defective_units = round(actual_output * defect_rate)
                good_units = actual_output - defective_units

                # cycle time (minutes per 100 units) - target metric for regression
                cycle_time_per_100 = round((run_time / max(actual_output, 1)) * 100, 3) if actual_output > 0 else None

                for cause, duration in downtime_events:
                    rows.append({
                        "shift_id": shift_id, "date": current_date, "line": line, "shift": shift,
                        "day_of_week": day_of_week, "is_weekend": is_weekend, "product_type": product_type,
                        "changeover_occurred": changeover_occurred, "operator_count": operator_count,
                        "record_type": "downtime", "downtime_cause": cause, "downtime_minutes": round(duration, 1),
                        "planned_minutes": planned_minutes, "run_time_minutes": round(run_time, 1),
                        "actual_output_units": actual_output, "good_units": good_units,
                        "defective_units": defective_units, "cycle_time_per_100": cycle_time_per_100,
                    })

                if len(downtime_events) == 0:
                    rows.append({
                        "shift_id": shift_id, "date": current_date, "line": line, "shift": shift,
                        "day_of_week": day_of_week, "is_weekend": is_weekend, "product_type": product_type,
                        "changeover_occurred": changeover_occurred, "operator_count": operator_count,
                        "record_type": "no_downtime", "downtime_cause": None, "downtime_minutes": 0,
                        "planned_minutes": planned_minutes, "run_time_minutes": round(run_time, 1),
                        "actual_output_units": actual_output, "good_units": good_units,
                        "defective_units": defective_units, "cycle_time_per_100": cycle_time_per_100,
                    })

                shift_id += 1

        current_date += timedelta(days=1)

    return pd.DataFrame(rows)


def generate_defect_records(shift_df, n_defect_records=6000):
    """Individual defect complaint-style records with text descriptions, for the NLP root-cause classifier."""
    rows = []
    defect_id = 1

    weighted_shifts = shift_df[shift_df["defective_units"] > 0]

    for _ in range(n_defect_records):
        sample = weighted_shifts.sample(1).iloc[0]
        root_cause = np.random.choice(
            DEFECT_ROOT_CAUSES,
            p=[0.35, 0.25, 0.25, 0.15] if sample["changeover_occurred"] else [0.30, 0.30, 0.20, 0.20]
        )
        text = np.random.choice(DEFECT_PHRASES[root_cause])
        noise_roll = np.random.random()
        if noise_roll < 0.35:
            # mix in a phrase from a different (plausible) root cause -- realistic ambiguity
            other_cause = np.random.choice([c for c in DEFECT_ROOT_CAUSES if c != root_cause])
            text += " " + np.random.choice(DEFECT_PHRASES[other_cause])
        elif noise_roll < 0.50:
            # generic, low-signal description (common in real defect logs)
            text = np.random.choice([
                "product did not meet quality standard during inspection",
                "batch flagged during routine quality check",
                "issue noted during final inspection before dispatch",
                "quality deviation observed on the line",
            ])

        rows.append({
            "defect_id": defect_id, "date": sample["date"], "line": sample["line"],
            "product_type": sample["product_type"], "root_cause_category": root_cause,
            "defect_description": text,
        })
        defect_id += 1

    return pd.DataFrame(rows)


def build_all():
    shift_df = generate_shift_records()
    defect_df = generate_defect_records(shift_df)

    shift_df.to_csv(f"{DATA_DIR}/shift_records.csv", index=False)
    defect_df.to_csv(f"{DATA_DIR}/defect_records.csv", index=False)

    print(f"Generated shift_records.csv -> {shift_df.shape[0]} rows")
    print(f"Generated defect_records.csv -> {defect_df.shape[0]} rows")
    print(f"\nDowntime cause distribution:")
    print(shift_df["downtime_cause"].value_counts())

    return shift_df, defect_df


if __name__ == "__main__":
    build_all()
