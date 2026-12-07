
import cv2
import pandas as pd

LANDMARK_CONNECTIONS = [
    ("shoulder", "hip"),
    ("hip", "knee"),
    ("knee", "ankle"),
    ("ankle", "heel"),
    ("heel", "foot_index")
]

def annotate_video(
    video_path,
    output_path,
    landmarks_df,
    rep_segments_df,
    rep_metrics_df,
    visibility_threshold=0.60
):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS.")

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create output video.")

    landmark_lookup = {
        (int(row["frame"]), row["landmark"]): row
        for _, row in landmarks_df.iterrows()
    }

    bottom_frames = {
        int(row["bottom_frame"]): int(row["rep_number"])
        for _, row in rep_segments_df.iterrows()
    }

    metrics_lookup = {
        int(row["rep_number"]): row
        for _, row in rep_metrics_df.iterrows()
    }

    frame_number = 0
    frames_written = 0

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            points = {}

            for name in [
                "shoulder", "hip", "knee",
                "ankle", "heel", "foot_index"
            ]:
                row = landmark_lookup.get((frame_number, name))

                if row is not None and row["visibility"] >= visibility_threshold:
                    x = int(float(row["x"]) * width)
                    y = int(float(row["y"]) * height)
                    points[name] = (x, y)

            # Draw skeleton connections.
            for start, end in LANDMARK_CONNECTIONS:
                if start in points and end in points:
                    cv2.line(
                        frame,
                        points[start],
                        points[end],
                        (0, 255, 0),
                        4
                    )

            # Draw detected landmarks.
            for name, (x, y) in points.items():
                cv2.circle(frame, (x, y), 7, (0, 0, 255), -1)

            # Highlight candidate bottom positions.
            for bottom_frame, rep_number in bottom_frames.items():
                if abs(frame_number - bottom_frame) <= 3:
                    if "hip" in points:
                        hx, hy = points["hip"]
                        cv2.circle(
                            frame, (hx, hy), 22, (0, 255, 255), 3
                        )

                        metric = metrics_lookup.get(rep_number)
                        angle_text = ""

                        if metric is not None:
                            angle = metric.get(
                                "torso_inclination_deg"
                            )
                            if pd.notna(angle):
                                angle_text = f" | Torso: {angle:.1f} deg"

                        label = f"REP {rep_number} - CANDIDATE BOTTOM{angle_text}"

                        font = cv2.FONT_HERSHEY_SIMPLEX
                        scale = 0.65
                        thickness = 2

                        text_size = cv2.getTextSize(
                            label, font, scale, thickness
                        )[0]

                        text_x = min(
                            max(10, hx + 25),
                            max(10, width - text_size[0] - 10)
                        )
                        text_y = max(
                            text_size[1] + 10,
                            hy - 20
                        )

                        cv2.putText(
                            frame,
                            label,
                            (text_x, text_y),
                            font,
                            scale,
                            (0, 255, 255),
                            thickness
                        )

            writer.write(frame)
            frames_written += 1
            frame_number += 1

    finally:
        cap.release()
        writer.release()

    check = cv2.VideoCapture(output_path)
    output_frames = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
    check.release()

    if frames_written == 0 or output_frames == 0:
        raise RuntimeError("Annotated video was not generated correctly.")

    return {
        "output_path": output_path,
        "frames_written": frames_written,
        "output_frames": output_frames,
        "fps": fps,
        "width": width,
        "height": height
    }
