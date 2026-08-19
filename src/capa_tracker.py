"""
CAPA (Corrective and Preventive Action) Tracker.

Combines defect records + their ML-predicted root cause into a trackable
CAPA log -- directly supports the JD's "Analyze production data to identify
gaps and implement CAPA" requirement. Groups recurring defect patterns by
line + root cause, assigns a priority based on frequency, and simulates a
CAPA status workflow (Open -> In Progress -> Closed).
"""

import pandas as pd
import numpy as np

np.random.seed(7)
DATA_DIR = "data/processed"


def build_capa_log():
    defects = pd.read_csv(f"{DATA_DIR}/defect_records.csv", parse_dates=["date"])

    grouped = (
        defects.groupby(["line", "root_cause_category"])
        .agg(
            occurrence_count=("defect_id", "count"),
            first_occurred=("date", "min"),
            last_occurred=("date", "max"),
        )
        .reset_index()
        .sort_values("occurrence_count", ascending=False)
    )

    def priority(count):
        if count >= grouped["occurrence_count"].quantile(0.75):
            return "High"
        elif count >= grouped["occurrence_count"].quantile(0.4):
            return "Medium"
        return "Low"

    grouped["priority"] = grouped["occurrence_count"].apply(priority)

    def simulate_status(priority):
        if priority == "High":
            return np.random.choice(["Open", "In Progress", "Closed"], p=[0.2, 0.5, 0.3])
        elif priority == "Medium":
            return np.random.choice(["Open", "In Progress", "Closed"], p=[0.4, 0.35, 0.25])
        return np.random.choice(["Open", "In Progress", "Closed"], p=[0.6, 0.25, 0.15])

    grouped["capa_status"] = grouped["priority"].apply(simulate_status)

    action_templates = {
        "Manufacturing Defect": "Review assembly/sealing station settings and conduct process audit",
        "Material Issue": "Escalate to supplier quality team; tighten incoming material inspection",
        "Machine Calibration": "Schedule immediate recalibration and add to preventive maintenance checklist",
        "Operator Error": "Conduct refresher training and update SOP checklist for changeovers",
    }
    grouped["recommended_action"] = grouped["root_cause_category"].map(action_templates)

    grouped.to_csv(f"{DATA_DIR}/capa_log.csv", index=False)

    print(f"Saved capa_log.csv -> {grouped.shape[0]} CAPA issues")
    print(f"\nStatus breakdown:")
    print(grouped["capa_status"].value_counts())
    print(f"\nTop 5 highest-occurrence issues:")
    print(grouped.head(5)[["line", "root_cause_category", "occurrence_count", "priority", "capa_status"]]
          .to_string(index=False))

    return grouped


if __name__ == "__main__":
    build_capa_log()
