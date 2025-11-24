import cv2
import mediapipe as mp
import csv
import os

# MediaPipe Pose setup
mp_pose = mp.solutions.pose

# Landmark index -> name mapping (33 landmarks)
POSE_LANDMARKS = {
    0: "nose", 1: "left_eye_inner", 2: "left_eye", 3: "left_eye_outer",
    4: "right_eye_inner", 5: "right_eye", 6: "right_eye_outer",
    7: "left_ear", 8: "right_ear", 9: "mouth_left", 10: "mouth_right",
    11: "left_shoulder", 12: "right_shoulder",
    13: "left_elbow", 14: "right_elbow",
    15: "left_wrist", 16: "right_wrist",
    17: "left_pinky", 18: "right_pinky",
    19: "left_index", 20: "right_index",
    21: "left_thumb", 22: "right_thumb",
    23: "left_hip", 24: "right_hip",
    25: "left_knee", 26: "right_knee",
    27: "left_ankle", 28: "right_ankle",
    29: "left_heel", 30: "right_heel",
    31: "left_foot_index", 32: "right_foot_index"
}

def main():
    video_path = "input.mp4"
    out_csv = "pose2d_mediapipe.csv"

    # Check if video exists
    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"Video '{video_path}' not found. Place input.mp4 in this folder."
        )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0  # fallback if metadata missing

    f = open(out_csv, "w", newline="")
    writer = csv.writer(f)
    writer.writerow([
        "frame", "t_sec", "landmark_id", "landmark_name",
        "x", "y", "z", "visibility"
    ])

    frame_idx = 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_sec = frame_idx / fps
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            result = pose.process(rgb)

            if result.pose_landmarks:
                for idx, lm in enumerate(result.pose_landmarks.landmark):
                    name = POSE_LANDMARKS.get(idx, f"landmark_{idx}")
                    writer.writerow([
                        frame_idx,
                        f"{t_sec:.6f}",
                        idx,
                        name,
                        f"{lm.x:.6f}",
                        f"{lm.y:.6f}",
                        f"{lm.z:.6f}",
                        f"{lm.visibility:.6f}"
                    ])

            frame_idx += 1

    f.close()
    cap.release()
    print(f"Completed. Output saved to {out_csv}")

if __name__ == "__main__":
    main()
