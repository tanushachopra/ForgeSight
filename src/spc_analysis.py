"""
Statistical Process Control (SPC) / Six Sigma module.

Classical (non-ML) quality control technique explicitly requested by the JD
("Knowledge of quality standards and methodologies, such as ISO 9001 or Six
Sigma"). Computes:

  - Control limits (UCL/LCL) using the standard 3-sigma rule on defect rate
    per shift, and flags out-of-control points
  - Process Capability Indices (Cp, Cpk) -- standard Six Sigma metrics that
    measure how well a process fits within specification limits

This is deliberately classical statistics, not ML -- distinct from the
Industry 4.0 project's ML-based anomaly detection, and it's exactly the
"Six Sigma" knowledge area the JD calls out.
"""

import pandas as pd
import numpy as np

DATA_DIR = "data/processed"

USL_DEFECT_RATE = 0.03
TARGET_DEFECT_RATE = 0.015


def load_data():
    return pd.read_csv(f"{DATA_DIR}/oee_shift_data.csv", parse_dates=["date"])


def compute_control_limits(df):
    df = df.copy()
    df["defect_rate"] = df["quality_loss_units"] / (df["good_units"] + df["defective_units"]).clip(lower=1)

    results = []
    for line, group in df.groupby("line"):
        mean_rate = group["defect_rate"].mean()
        std_rate = group["defect_rate"].std()
        ucl = mean_rate + 3 * std_rate
        lcl = max(0, mean_rate - 3 * std_rate)

        group = group.copy()
        group["ucl"] = ucl
        group["lcl"] = lcl
        group["center_line"] = mean_rate
        group["out_of_control"] = (group["defect_rate"] > ucl) | (group["defect_rate"] < lcl)

        results.append(group)

    return pd.concat(results, ignore_index=True)


def compute_process_capability(df):
    results = []
    for line, group in df.groupby("line"):
        mean_rate = group["defect_rate"].mean()
        std_rate = group["defect_rate"].std()

        if std_rate == 0 or pd.isna(std_rate):
            cp, cpk = np.nan, np.nan
        else:
            cp = (USL_DEFECT_RATE - 0) / (6 * std_rate)
            cpk = (USL_DEFECT_RATE - mean_rate) / (3 * std_rate)

        results.append({
            "line": line,
            "mean_defect_rate": mean_rate,
            "std_defect_rate": std_rate,
            "cp": cp,
            "cpk": cpk,
            "meets_target": mean_rate < TARGET_DEFECT_RATE,
        })

    return pd.DataFrame(results)


def build_spc_analysis():
    df = load_data()
    spc_df = compute_control_limits(df)
    capability_df = compute_process_capability(spc_df)

    spc_df.to_csv(f"{DATA_DIR}/spc_control_data.csv", index=False)
    capability_df.to_csv(f"{DATA_DIR}/process_capability.csv", index=False)

    print(f"Saved spc_control_data.csv -> {spc_df.shape[0]} rows")
    print(f"Out-of-control points flagged: {spc_df['out_of_control'].sum()}")
    print(f"\nProcess capability by line:")
    print(capability_df.to_string(index=False))
    total_defect_rate = spc_df['quality_loss_units'].sum() / (spc_df['good_units'].sum() + spc_df['defective_units'].sum()) * 100
    print(f"\nOverall defect rate: {total_defect_rate:.2f}%")
    print(f"JD target: below 1.5%")

    return spc_df, capability_df


if __name__ == "__main__":
    build_spc_analysis()
