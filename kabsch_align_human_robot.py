import pandas as pd
import numpy as np
import os

IN_CSV = "pose2d_arms_normalized.csv"
OUT_CSV = "robot_arms_trajectory.csv"

# Landmarks used for Kabsch alignment (one arm)
ALIGN_LANDMARKS = ["left_shoulder", "left_elbow", "left_wrist"]

# ------------------------------------------------------------------------------
# 1. Define robot reference points (in robot base frame, meters)
#    YOU MUST FILL THESE VALUES from your robot model.
#    Keys must match ALIGN_LANDMARKS.
# ------------------------------------------------------------------------------
ROBOT_REF_POINTS = {
    "left_shoulder": np.array([0.30,  0.10, 0.40]),  # example values
    "left_elbow":    np.array([0.45,  0.10, 0.40]),
    "left_wrist":    np.array([0.60,  0.10, 0.40]),
}

# ------------------------------------------------------------------------------
# 2. Kabsch / Procrustes: compute R, s, t
# ------------------------------------------------------------------------------

def kabsch(P, Q, with_scale=True):
    """
    P: Nx3 matrix of human points
    Q: Nx3 matrix of robot points
    Returns: R (3x3), t (3,), s (float)
    Solves Q ≈ s * R * P + t
    """

    assert P.shape == Q.shape
    N = P.shape[0]

    # Centroids
    centroid_P = P.mean(axis=0)
    centroid_Q = Q.mean(axis=0)

    # Centered coordinates
    P_centered = P - centroid_P
    Q_centered = Q - centroid_Q

    # Optional scale from RMS distances
    if with_scale:
        # Frobenius norms
        var_P = np.sum(np.sum(P_centered**2, axis=0))
        var_Q = np.sum(np.sum(Q_centered**2, axis=0))
        if var_P < 1e-9:
            raise ValueError("Degenerate P: variance too small.")
        s = np.sqrt(var_Q / var_P)
    else:
        s = 1.0

    # Covariance matrix
    H = P_centered.T @ Q_centered

    # SVD
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Fix reflection if necessary (det(R) should be +1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Translation
    t = centroid_Q - s * R @ centroid_P

    return R, t, s

# ------------------------------------------------------------------------------
# 3. Load human data and compute transform from a reference frame
# ------------------------------------------------------------------------------

def compute_transform(df, ref_frame=0):
    """
    Pick one reference frame from df, build P (human) and Q (robot) for ALIGN_LANDMARKS,
    and compute R, t, s by Kabsch.
    """

    df_ref = df[df["frame"] == ref_frame]
    if df_ref.empty:
        raise ValueError(f"No data for reference frame {ref_frame}")

    # We expect x_norm, y_norm, z_norm
    P_list = []
    Q_list = []
    for name in ALIGN_LANDMARKS:
        row = df_ref[df_ref["landmark_name"] == name]
        if row.empty:
            raise ValueError(f"Missing landmark '{name}' in frame {ref_frame}")
        x = float(row["x_norm"].values[0])
        y = float(row["y_norm"].values[0])
        z = float(row["z_norm"].values[0])

        P_list.append([x, y, z])

        if name not in ROBOT_REF_POINTS:
            raise ValueError(f"ROBOT_REF_POINTS has no entry for '{name}'")
        Q_list.append(ROBOT_REF_POINTS[name])

    P = np.array(P_list)  # Nx3
    Q = np.array(Q_list)  # Nx3

    R, t, s = kabsch(P, Q, with_scale=True)
    return R, t, s

# ------------------------------------------------------------------------------
# 4. Apply transform to all frames
# ------------------------------------------------------------------------------

def main():
    if not os.path.exists(IN_CSV):
        raise FileNotFoundError(f"{IN_CSV} not found in current directory.")

    df = pd.read_csv(IN_CSV)

    required_cols = ["frame", "t_sec", "landmark_name",
                     "x_norm", "y_norm", "z_norm"]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Missing column '{c}' in {IN_CSV}")

    # Use main person_id if column exists
    if "person_id" not in df.columns:
        df["person_id"] = 0
    main_pid = df["person_id"].mode()[0]
    df = df[df["person_id"] == main_pid].copy()

    # Ensure sorted for readability
    df = df.sort_values(["frame", "landmark_name"])

    # Compute Kabsch transform from reference frame 0 (you can change this)
    print("Computing Kabsch transform from frame 0 ...")
    R, t, s = compute_transform(df, ref_frame=0)
    print("R =\n", R)
    print("t =", t)
    print("s =", s)

    # Create columns for robot coordinates
    df["X_robot"] = np.nan
    df["Y_robot"] = np.nan
    df["Z_robot"] = np.nan

    # Apply transform to ALL normalized points
    # p_norm = [x_norm, y_norm, z_norm]
    # p_robot = s * R @ p_norm + t
    pts = df[["x_norm", "y_norm", "z_norm"]].values.astype(float)
    Pmat = pts.T  # 3 x N
    Qmat = s * (R @ Pmat) + t.reshape(3, 1)
    df["X_robot"] = Qmat[0, :]
    df["Y_robot"] = Qmat[1, :]
    df["Z_robot"] = Qmat[2, :]

    # Save
    cols = [
        "frame", "t_sec", "person_id",
        "landmark_name",
        "x_norm", "y_norm", "z_norm",
        "X_robot", "Y_robot", "Z_robot"
    ]
    cols = [c for c in cols if c in df.columns]
    df[cols].to_csv(OUT_CSV, index=False)
    print(f"Done. Wrote {OUT_CSV}")

if __name__ == "__main__":
    main()

