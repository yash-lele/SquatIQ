
import cv2
import pandas as pd

from engine.pose_estimator import PoseEstimator


def process_video(video_path, model_path, visibility_threshold=0.60):
    """
    Extract pose landmarks from every frame of a video.

    Returns:
        landmarks_df: One row per detected landmark per frame.
        metadata: Video properties and processing summary.
    """

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    expected_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if not fps or fps <= 0:
        cap.release()
        raise ValueError("Video has invalid or unavailable FPS.")

    estimator = PoseEstimator(model_path)

    records = []
    frames_processed = 0
    frames_with_pose = 0
    previous_timestamp = -1
    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            timestamp_ms = int(round(frames_processed * 1000 / fps))
            timestamp_ms = max(timestamp_ms, previous_timestamp + 1)
            previous_timestamp = timestamp_ms

            frame_records = estimator.process_frame(
                frame_bgr=frame,
                frame_number=frames_processed,
                timestamp_ms=timestamp_ms
            )

            if frame_records:
                frames_with_pose += 1

                for record in frame_records:
                    record["timestamp_sec"] = timestamp_ms / 1000
                    records.append(record)

            frames_processed += 1

    finally:
        cap.release()
        estimator.close()

    landmarks_df = pd.DataFrame(records)

    if not landmarks_df.empty:
        landmarks_df["reliable"] = (
            landmarks_df["visibility"] >= visibility_threshold
        )

    metadata = {
        "video_path": video_path,
        "fps": fps,
        "width": width,
        "height": height,
        "expected_frames": expected_frames,
        "frames_processed": frames_processed,
        "frames_with_pose": frames_with_pose,
        "pose_detection_rate": (
            frames_with_pose / frames_processed
            if frames_processed else 0
        ),
        "duration_sec": (
            frames_processed / fps if frames_processed else 0
        ),
        "landmark_records": len(landmarks_df),
        "visibility_threshold": visibility_threshold
    }

    return landmarks_df, metadata
