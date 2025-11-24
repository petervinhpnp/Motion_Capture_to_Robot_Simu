import pandas as pd
import numpy as np

# Which arm joints we care about
ARM_LANDMARKS = [
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_pinky", "right_pinky",
]

def exponential_moving_average(values, alpha=0.2):
    """Simple EMA smoother: y_t = alpha*x_t + (1-alpha)*y_{t-1}"""
    if len(values) == 0:
        return values
    ema = np.zeros_like(values, dtype=float)
    ema[0] = values[0]
    for i in range(1, len(values)):
        ema[i] = alpha * values[i] + (1.0 - alpha) * ema[i-1]
    return ema

def main():
    in_csv = "pose2d_mediapipe.csv"
    out_csv = "pose2d_arms_smooth.csv"

    print(f"Loading {in_csv} ...")
    df = pd.read_csv(in_csv)

    # Filter only the arm joints
    df_arm = df[df["landmark_name"].isin(ARM_LANDMARKS)].copy()

    # If there is any chance of multiple persons, restrict to the main one
    # (MediaPipe usually yields one skeleton; if you never have multi-person, you can drop this.)
    if "person_id" in df_arm.columns:
        # keep the most frequent person_id
        main_pid = df_arm["person_id"].mode()[0]
        df_arm = df_arm[df_arm["person_id"] == main_pid].copy()
    else:
        # create a dummy person_id column for consistency
        df_arm["person_id"] = 0

    # Sort by time to ensure correct ordering
    df_arm = df_arm.sort_values(["landmark_name", "frame"])

    # Prepare new columns for smoothed values
    df_arm["x_smooth"] = np.nan
    df_arm["y_smooth"] = np.nan
    df_arm["z_smooth"] = np.nan

    # Apply EMA per joint (and per person if relevant)
    alpha = 0.2  # smoothing factor; smaller = smoother but more lag
    grouped = df_arm.groupby(["person_id", "landmark_name"], sort=False)

    print("Smoothing trajectories ...")
    for (pid, lname), group_idx in grouped.groups.items():
        idx = df_arm.index[df_arm.index.isin(group_idx)]
        # Extract sequences
        x_vals = df_arm.loc[idx, "x"].values.astype(float)
        y_vals = df_arm.loc[idx, "y"].values.astype(float)
        z_vals = df_arm.loc[idx, "z"].values.astype(float)

        x_s = exponential_moving_average(x_vals, alpha=alpha)
        y_s = exponential_moving_average(y_vals, alpha=alpha)
        z_s = exponential_moving_average(z_vals, alpha=alpha)

        df_arm.loc[idx, "x_smooth"] = x_s
        df_arm.loc[idx, "y_smooth"] = y_s
        df_arm.loc[idx, "z_smooth"] = z_s

    # Reorder columns for clarity
    cols = [
        "frame", "t_sec", "person_id",
        "landmark_id", "landmark_name",
        "x", "y", "z", "visibility",
        "x_smooth", "y_smooth", "z_smooth"
    ]
    cols = [c for c in cols if c in df_arm.columns]
    df_arm = df_arm[cols]

    df_arm.to_csv(out_csv, index=False)
    print(f"Done. Wrote {out_csv}")

if __name__ == "__main__":
    main()
