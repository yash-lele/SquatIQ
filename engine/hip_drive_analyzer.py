
import numpy as np
import pandas as pd


def get_landmark(
    landmarks_df,
    frame,
    landmark_name,
    visibility_threshold=0.60
):
    """
    Retrieve a landmark for a specific video frame.
    Returns x, y and visibility, or None if unreliable.
    """

    match = landmarks_df[
        (landmarks_df["frame"] == frame) &
        (landmarks_df["landmark"] == landmark_name)
    ]

    if match.empty:
        return None

    row = match.iloc[0]

    if pd.isna(row["visibility"]):
        return None

    if row["visibility"] < visibility_threshold:
        return None

    if pd.isna(row["x"]) or pd.isna(row["y"]):
        return None

    return {
        "x": float(row["x"]),
        "y": float(row["y"]),
        "visibility": float(row["visibility"])
    }


def analyze_hip_drive(
    landmarks_df,
    rep_segments_df,
    visibility_threshold=0.60
):
    """
    Measure 2D hip movement during the ascent of each
    candidate squat repetition.

    Measurements:
    - Upward hip displacement.
    - Change in horizontal hip position relative to ankle.
    - Ankle reference drift.

    Coordinates are normalized image coordinates.
    These measurements are observations, not technique scores.
    """

    if landmarks_df is None or landmarks_df.empty:
        raise ValueError("Landmark data is empty.")

    if rep_segments_df is None or rep_segments_df.empty:
        raise ValueError("No candidate repetitions supplied.")

    required_landmark_columns = {
        "frame", "landmark", "x", "y", "visibility"
    }

    missing = required_landmark_columns - set(
        landmarks_df.columns
    )

    if missing:
        raise ValueError(
            f"Landmark data missing columns: {sorted(missing)}"
        )

    required_rep_columns = {
        "rep_number", "bottom_frame", "end_frame"
    }

    missing = required_rep_columns - set(
        rep_segments_df.columns
    )

    if missing:
        raise ValueError(
            f"Rep segments missing columns: {sorted(missing)}"
        )

    results = []

    for _, rep in rep_segments_df.iterrows():

        rep_number = int(rep["rep_number"])

        bottom_frame = int(rep["bottom_frame"])
        end_frame = int(rep["end_frame"])

        bottom_hip = get_landmark(
            landmarks_df,
            bottom_frame,
            "hip",
            visibility_threshold
        )

        end_hip = get_landmark(
            landmarks_df,
            end_frame,
            "hip",
            visibility_threshold
        )

        bottom_ankle = get_landmark(
            landmarks_df,
            bottom_frame,
            "ankle",
            visibility_threshold
        )

        end_ankle = get_landmark(
            landmarks_df,
            end_frame,
            "ankle",
            visibility_threshold
        )

        result = {
            "rep_number": rep_number,
            "bottom_frame": bottom_frame,
            "end_frame": end_frame,
            "upward_displacement": None,
            "forward_relative_displacement": None,
            "foot_reference_drift": None,
            "measurement_status": "insufficient evidence"
        }

        # Require reliable hip and ankle landmarks
        # at both the bottom and end of ascent.
        if all([
            bottom_hip is not None,
            end_hip is not None,
            bottom_ankle is not None,
            end_ankle is not None
        ]):

            # Image y increases downwards.
            # Positive value therefore represents upward movement.
            upward_displacement = (
                bottom_hip["y"] - end_hip["y"]
            )

            # Horizontal movement of hip relative to ankle.
            # Sign is not interpreted as forward/backward.
            bottom_relative_x = (
                bottom_hip["x"] - bottom_ankle["x"]
            )

            end_relative_x = (
                end_hip["x"] - end_ankle["x"]
            )

            relative_horizontal_displacement = (
                end_relative_x - bottom_relative_x
            )

            # Measures whether the ankle reference moved
            # between the two sampled frames.
            ankle_drift = np.sqrt(
                (end_ankle["x"] - bottom_ankle["x"]) ** 2 +
                (end_ankle["y"] - bottom_ankle["y"]) ** 2
            )

            result.update({
                "upward_displacement": float(
                    upward_displacement
                ),
                "forward_relative_displacement": float(
                    relative_horizontal_displacement
                ),
                "foot_reference_drift": float(
                    ankle_drift
                ),
                "measurement_status": "measured"
            })

        results.append(result)

    return pd.DataFrame(results)
