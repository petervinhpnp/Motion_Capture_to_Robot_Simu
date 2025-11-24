import pandas as pd
import matplotlib.pyplot as plt
import os

CSV_FILE = "pose2d_arms_smooth.csv"

def plot_joint_over_time(df, joint_name):
    df_j = df[df["landmark_name"] == joint_name].sort_values("frame")
    if df_j.empty:
        print(f"[WARN] No data for joint '{joint_name}'")
        return

    t = df_j["t_sec"].values
    x = df_j["x_smooth"].values
    y = df_j["y_smooth"].values
    z = df_j["z_smooth"].values

    plt.figure()
    plt.subplot(3, 1, 1)
    plt.plot(t, x)
    plt.title(f"{joint_name} – x_smooth vs time")
    plt.xlabel("time [s]")
    plt.ylabel("x_smooth")

    plt.subplot(3, 1, 2)
    plt.plot(t, y)
    plt.title(f"{joint_name} – y_smooth vs time")
    plt.xlabel("time [s]")
    plt.ylabel("y_smooth")

    plt.subplot(3, 1, 3)
    plt.plot(t, z)
    plt.title(f"{joint_name} – z_smooth vs time")
    plt.xlabel("time [s]")
    plt.ylabel("z_smooth")

    plt.tight_layout()
    plt.show()

def plot_joint_xy(df, joint_name):
    df_j = df[df["landmark_name"] == joint_name].sort_values("frame")
    if df_j.empty:
        print(f"[WARN] No data for joint '{joint_name}'")
        return

    x = df_j["x_smooth"].values
    y = df_j["y_smooth"].values

    plt.figure()
    plt.plot(x, y, marker=".", linestyle="-")
    plt.gca().invert_yaxis()  # image coords: y downwards
    plt.title(f"{joint_name} – 2D trajectory (image coords)")
    plt.xlabel("x_smooth")
    plt.ylabel("y_smooth")
    plt.axis("equal")
    plt.show()

def main():
    if not os.path.exists(CSV_FILE):
        raise FileNotFoundError(f"{CSV_FILE} not found in current directory.")

    df = pd.read_csv(CSV_FILE)

    # Choose joints to inspect
    joints_to_plot = [
        "left_wrist", "right_wrist",
        "left_elbow", "right_elbow",
        "left_shoulder", "right_shoulder",
    ]

    print("Available joints in file:", sorted(df["landmark_name"].unique()))
    print("Plotting time-series and XY trajectories for:")
    print(", ".join(joints_to_plot))

    for j in joints_to_plot:
        print(f"\n[INFO] Plotting {j} over time ...")
        plot_joint_over_time(df, j)
        print(f"[INFO] Plotting {j} XY trajectory ...")
        plot_joint_xy(df, j)

if __name__ == "__main__":
    main()
