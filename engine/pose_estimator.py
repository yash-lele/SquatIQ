
import cv2
import mediapipe as mp


PRIMARY_LANDMARKS = {
    11: "shoulder",
    23: "hip",
    25: "knee",
    27: "ankle",
    29: "heel",
    31: "foot_index"
}


class PoseEstimator:
    def __init__(self, model_path):
        base_options = mp.tasks.BaseOptions(
            model_asset_path=model_path
        )

        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.landmarker = (
            mp.tasks.vision.PoseLandmarker.create_from_options(options)
        )
        self.previous_timestamp = -1

    def process_frame(self, frame_bgr, frame_number, timestamp_ms):
        if timestamp_ms <= self.previous_timestamp:
            raise ValueError(
                "Timestamps must increase strictly between video frames."
            )

        self.previous_timestamp = timestamp_ms

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb
        )

        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        records = []

        if result.pose_landmarks:
            landmarks = result.pose_landmarks[0]

            for landmark_id, landmark_name in PRIMARY_LANDMARKS.items():
                point = landmarks[landmark_id]

                records.append({
                    "frame": frame_number,
                    "timestamp_ms": timestamp_ms,
                    "landmark": landmark_name,
                    "x": point.x,
                    "y": point.y,
                    "visibility": point.visibility
                })

        return records

    def close(self):
        self.landmarker.close()
