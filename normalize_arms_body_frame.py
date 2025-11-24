import pandas as pd
import numpy as np
import os

IN_CSV = "pose2d_arms_smooth.csv"
OUT_CSV = "pose2d_arms_normalized.csv"

LEFT_SH = "left_shoulder"
RIGHT_SH = "right_shoulder"

def main():
    if not os.path.exists(IN_CSV):
        raise FileNotFoundError(f"{IN_CSV} not found in current directory.")

    df = pd.read_csv(IN_CSV)

    required_cols = ["frame", "t_sec", "landmark_name",
                     "x_smooth", "y_smooth", "z_smooth"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in {IN_CSV}")

    # Ensure person_id exists (if not, create dummy)
    if "person_id" not in df.columns:
        df["person_id"] = 0

    # Work only on the main person_id (if multiple)
    main_pid = df["person_id"].mode()[0]
    df = df[df["person_id"] == main_pid].copy()

    # Create columns for normalized coordinates
    df["x_norm"] = np.nan
    df["y_norm"] = np.nan
    df["z_norm"] = np.nan
    df["valid_norm"] = False  # True if we could compute normalized coords

    # Group by frame
    grouped = df.groupby("frame")

    for frame_id, group in grouped:
        # Get shoulder positions for this frame
        g = group.set_index("landmark_name")

        if LEFT_SH not in g.index or RIGHT_SH not in g.index:
            # Cannot normalize this frame (missing shoulders)
            continue

        lx = g.at[LEFT_SH, "x_smooth"]
        ly = g.at[LEFT_SH, "y_smooth"]
        lz = g.at[LEFT_SH, "z_smooth"]

        rx = g.at[RIGHT_SH, "x_smooth"]
        ry = g.at[RIGHT_SH, "y_smooth"]
        rz = g.at[RIGHT_SH, "z_smooth"]

        # Shoulder center
        cx = 0.5 * (lx + rx)
        cy = 0.5 * (ly + ry)
        cz = 0.5 * (lz + rz)

        # Shoulder width (in image-normalized space)
        shoulder_width = np.sqrt((rx - lx)**2 + (ry - ly)**2 + (rz - lz)**2)
        # Fallback: if depth is noisy, you can drop z in the distance:
        if shoulder_width <= 1e-6:
            # Degenerate frame, skip
            continue

        idx = group.index  # row indices in df for this frame
        # Center, scale
        df.loc[idx, "x_norm"] = (df.loc[idx, "x_smooth"] - cx) / shoulder_width
        df.loc[idx, "y_norm"] = (df.loc[idx, "y_smooth"] - cy) / shoulder_width
        df.loc[idx, "z_norm"] = (df.loc[idx, "z_smooth"] - cz) / shoulder_width
        df.loc[idx, "valid_norm"] = True

    # Sort for readability
    df = df.sort_values(["frame", "landmark_name"])

    # Save to CSV
    cols = [
        "frame", "t_sec", "person_id",
        "landmark_id", "landmark_name",
        "x_smooth", "y_smooth", "z_smooth",
        "x_norm", "y_norm", "z_norm",
        "visibility", "valid_norm"
    ]
    cols = [c for c in cols if c in df.columns]
    df[cols].to_csv(OUT_CSV, index=False)

    print(f"Done. Wrote {OUT_CSV}")
    print("Normalized coordinates are in body-centric shoulder frame:")
    print("- origin: shoulder midpoint")
    print("- scale: shoulder width => unitless coordinates")

if __name__ == "__main__":
    main()
