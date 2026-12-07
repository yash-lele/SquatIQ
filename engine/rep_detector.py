
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, savgol_filter


def detect_repetitions(landmarks_df, fps):
    if landmarks_df.empty:
        raise ValueError("No landmarks available.")

    hip_data = (
        landmarks_df[landmarks_df["landmark"] == "hip"]
        .sort_values("frame")
        .drop_duplicates(subset="frame")
        .copy()
    )

    if len(hip_data) < 11:
        raise ValueError("Not enough hip observations.")

    # Use actual video frame numbers, not original DataFrame row indices.
    first_frame = int(hip_data["frame"].min())
    last_frame = int(hip_data["frame"].max())

    hip_data = hip_data.set_index("frame").reindex(
        range(first_frame, last_frame + 1)
    )

    hip_data["y"] = hip_data["y"].interpolate(
        limit_direction="both"
    )

    if hip_data["y"].isna().any():
        raise ValueError("Hip signal contains missing values.")

    window_length = min(11, len(hip_data))
    if window_length % 2 == 0:
        window_length -= 1

    hip_data["y_smooth"] = savgol_filter(
        hip_data["y"].values,
        window_length=window_length,
        polyorder=2
    )

    movement_df = pd.DataFrame({
        "frame": hip_data.index,
        "timestamp_sec": hip_data.index / fps,
        "hip_y": hip_data["y_smooth"].values
    })

    signal = movement_df["hip_y"].values
    movement_range = np.ptp(signal)

    minimum_distance = max(1, int(0.8 * fps))
    minimum_prominence = max(0.015, movement_range * 0.15)

    bottom_indices, bottom_properties = find_peaks(
        signal,
        distance=minimum_distance,
        prominence=minimum_prominence
    )

    standing_indices, standing_properties = find_peaks(
        -signal,
        distance=max(1, int(0.5 * fps)),
        prominence=0.008
    )

    # Add video boundaries as possible standing positions.
    # These are candidates and must be visually checked.
    standing_candidates = sorted(set(
        [0, len(signal) - 1] + standing_indices.tolist()
    ))

    segments = []

    for i, bottom_index in enumerate(bottom_indices):
        previous = [
            idx for idx in standing_candidates if idx < bottom_index
        ]
        following = [
            idx for idx in standing_candidates if idx > bottom_index
        ]

        if not previous or not following:
            continue

        start_index = previous[-1]
        end_index = following[0]

        segments.append({
            "bottom_frame": int(movement_df.iloc[bottom_index]["frame"]),
            "bottom_time": float(movement_df.iloc[bottom_index]["timestamp_sec"]),
            "start_frame": int(movement_df.iloc[start_index]["frame"]),
            "start_time": float(movement_df.iloc[start_index]["timestamp_sec"]),
            "end_frame": int(movement_df.iloc[end_index]["frame"]),
            "end_time": float(movement_df.iloc[end_index]["timestamp_sec"]),
            "bottom_prominence": float(
                bottom_properties["prominences"][i]
            )
        })

    rep_segments_df = pd.DataFrame(segments)

    if not rep_segments_df.empty:
        rep_segments_df = rep_segments_df.sort_values(
            "bottom_frame"
        ).reset_index(drop=True)

        rep_segments_df.insert(
            0, "rep_number", range(1, len(rep_segments_df) + 1)
        )

    return movement_df, rep_segments_df
