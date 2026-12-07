
import math
import numpy as np
import pandas as pd


def calculate_angle(a, b, c):
    """Calculate the 2D angle ABC in degrees."""
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator == 0:
        return None

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return float(np.degrees(np.arccos(cosine)))


def get_landmark(landmarks_df, frame, landmark_name,
                 visibility_threshold=0.60):
    rows = landmarks_df[
        (landmarks_df["frame"] == frame) &
        (landmarks_df["landmark"] == landmark_name)
    ]

    if rows.empty:
        return None

    point = rows.iloc[0]

    if point["visibility"] < visibility_threshold:
        return None

    return {
        "x": float(point["x"]),
        "y": float(point["y"]),
        "visibility": float(point["visibility"])
    }


def calculate_rep_metrics(
    landmarks_df,
    rep_segments_df,
    fps,
    visibility_threshold=0.60
):
    results = []

    for _, rep in rep_segments_df.iterrows():
        start_frame = int(rep["start_frame"])
        bottom_frame = int(rep["bottom_frame"])
        end_frame = int(rep["end_frame"])

        start_time = start_frame / fps
        bottom_time = bottom_frame / fps
        end_time = end_frame / fps

        hip_start = get_landmark(
            landmarks_df, start_frame, "hip", visibility_threshold
        )
        hip_bottom = get_landmark(
            landmarks_df, bottom_frame, "hip", visibility_threshold
        )

        shoulder_bottom = get_landmark(
            landmarks_df, bottom_frame, "shoulder", visibility_threshold
        )
        knee_bottom = get_landmark(
            landmarks_df, bottom_frame, "knee", visibility_threshold
        )
        ankle_bottom = get_landmark(
            landmarks_df, bottom_frame, "ankle", visibility_threshold
        )

        knee_angle = None
        torso_inclination = None
        hip_displacement = None

        if hip_bottom and knee_bottom and ankle_bottom:
            knee_angle = calculate_angle(
                (hip_bottom["x"], hip_bottom["y"]),
                (knee_bottom["x"], knee_bottom["y"]),
                (ankle_bottom["x"], ankle_bottom["y"])
            )

        if shoulder_bottom and hip_bottom:
            dx = shoulder_bottom["x"] - hip_bottom["x"]
            dy = shoulder_bottom["y"] - hip_bottom["y"]

            torso_inclination = float(
                math.degrees(math.atan2(abs(dx), abs(dy)))
            )

        if hip_start and hip_bottom:
            hip_displacement = abs(
                hip_bottom["y"] - hip_start["y"]
            )

        results.append({
            "rep_number": int(rep["rep_number"]),
            "start_time_sec": start_time,
            "bottom_time_sec": bottom_time,
            "end_time_sec": end_time,
            "rep_duration_sec": end_time - start_time,
            "descent_duration_sec": bottom_time - start_time,
            "ascent_duration_sec": end_time - bottom_time,
            "hip_vertical_displacement": hip_displacement,
            "knee_angle_deg": knee_angle,
            "torso_inclination_deg": torso_inclination,
            "measurement_visibility_threshold": visibility_threshold
        })

    return pd.DataFrame(results)
