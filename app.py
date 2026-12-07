
import json
import tempfile
from pathlib import Path

import cv2
import streamlit as st

from engine.video_processor import process_video
from engine.rep_detector import detect_repetitions
from engine.movement_metrics import calculate_rep_metrics
from engine.assessment_engine import build_assessment
from engine.video_annotator import annotate_video
from engine.hip_drive_analyzer import analyze_hip_drive

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="SquatIQ – AI Squat Coach",
    page_icon="🏋️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "assets" / "pose_landmarker_lite.task"
SKILL_PATH = BASE_DIR / "skills" / "squat_technique_skill.json"

MAX_VIDEO_DURATION_SEC = 30
VISIBILITY_THRESHOLD = 0.60


# ==========================================================
# 2. PAGE HEADER
# ==========================================================

st.title("🏋️ SquatIQ – AI Squat Coach")

st.caption(
    "Computer-vision-assisted analysis of barbell squat movement "
    "using side-view video."
)

st.info(
    "SquatIQ currently provides movement measurements and "
    "evidence-based observations. Automated technique verdicts "
    "have not yet been validated."
)


# ==========================================================
# 3. RECORDING REQUIREMENTS
# ==========================================================

with st.expander("Video recording requirements", expanded=True):

    st.markdown(
        """
        For the best analysis:

        - Upload an MP4 or MOV video.
        - Record from a side-view camera angle.
        - Keep your full body visible.
        - Keep hips, knees, ankles and feet in the frame.
        - Keep the barbell visible where possible.
        - Use good lighting.
        - Avoid objects obstructing the body.
        - Include multiple squat repetitions.
        - Maximum video duration: 30 seconds.

        **Assessment limitation:** Some technique criteria require
        a front or oblique camera view. These will be marked
        `cannot assess` when evidence is insufficient.
        """
    )


# ==========================================================
# 4. VIDEO UPLOAD
# ==========================================================

uploaded_file = st.file_uploader(
    "Upload your squat video",
    type=["mp4", "mov"],
    help="Upload a side-view barbell squat recording."
)


# ==========================================================
# 5. HELPER FUNCTIONS
# ==========================================================

def get_video_metadata(video_path):

    """Read video properties before running pose estimation."""

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Unable to open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    if fps <= 0:
        raise ValueError("Invalid video frame rate.")

    duration = frame_count / fps

    return {
        "fps": float(fps),
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_sec": duration
    }



def display_findings(findings_df):
    """Display assessment findings as a structured coaching report."""

    if findings_df.empty:
        st.warning("No assessment findings were generated.")
        return

    # Helper to format measurement values
    def format_measurement(value):
        if isinstance(value, (int, float)):
            return f"{value:.3f}"
        return str(value)

    # Status presentation
    def get_status_label(status):
        status = str(status).lower()

        labels = {
            "meets standard": ("🟢", "Meets standard"),
            "does not meet standard": ("🔴", "Does not meet standard"),
            "cannot assess": ("⚪", "Cannot assess")
        }

        return labels.get(
            status,
            ("⚪", status.replace("_", " ").title())
        )

    # Overall report header
    total_findings = len(findings_df)
    total_reps = findings_df["rep_number"].nunique()
    cannot_assess = (
        findings_df["status"].astype(str).str.lower()
        == "cannot assess"
    ).sum()

    st.markdown("## AI Squat Coaching Report")

    col1, col2, col3 = st.columns(3)

    col1.metric("Candidate repetitions", total_reps)
    col2.metric("Technique findings", total_findings)
    col3.metric("Cannot assess", cannot_assess)

    st.caption(
        "Findings are based on available video evidence. "
        "Cannot assess does not mean incorrect technique."
    )

    st.divider()

    # One section per repetition
    for rep_number in sorted(findings_df["rep_number"].unique()):

        rep_findings = findings_df[
            findings_df["rep_number"] == rep_number
        ]

        st.markdown(f"### Repetition {rep_number}")

        for _, finding in rep_findings.iterrows():

            criterion = finding.get(
                "criterion_name",
                finding.get("criterion_id", "Technique criterion")
            )

            criterion_id = finding.get("criterion_id", "")
            status = finding.get("status", "cannot assess")
            evidence_state = finding.get(
                "evidence_state", "not available"
            )

            #status_icon, status_text = get_status_label(status)
            # Use evidence availability for the heading,
            # rather than repeating "Cannot assess".

            if evidence_state == "partially measured":
                status_icon = "🟡"
                status_text = "Partially measured"

            elif evidence_state == "measured":
                status_icon = "🔵"
                status_text = "Measurements available"

            else:
                status_icon = "⚪"
                status_text = "Not measured"

            with st.expander(
                f"{criterion}  |  {status_icon} {status_text}",
                expanded=(criterion_id == "SQ05")
            ):

                # Status and evidence
                col1, col2 = st.columns(2)

                col1.markdown("**Evidence status**")
                col1.write(status_text)

                col2.markdown("**Technique assessment**")
                col2.write(
                    str(status).replace("_", " ").title()
                )

                timestamp = finding.get("timestamp_sec")

                if timestamp is not None:
                    st.caption(
                        f"Candidate bottom: {timestamp:.2f} seconds"
                    )

                st.divider()

                # Observation
                st.markdown("#### What SquatIQ observed")
                st.write(
                    finding.get("observation", "Not available.")
                )

                # Measurements
                measurements = finding.get("measurement", {})

                if isinstance(measurements, dict) and measurements:
                    st.markdown("#### Measured values")

                    measurement_cols = st.columns(
                        min(len(measurements), 3)
                    )

                    for index, (key, value) in enumerate(
                        measurements.items()
                    ):
                        col = measurement_cols[
                            index % len(measurement_cols)
                        ]

                        readable_name = (
                            key.replace("_normalized", "")
                               .replace("_", " ")
                               .title()
                        )

                        with col:
                            st.metric(
                                label=readable_name,
                                value=format_measurement(value)
                            )

                # Explanation
                st.markdown("#### What the reference says")
                st.write(
                    finding.get("explanation", "Not available.")
                )

                # Coaching feedback
                st.markdown("#### Coaching feedback")
                st.info(
                    finding.get("feedback", "Not available.")
                )

                # Evidence details
                evidence = finding.get("evidence", [])

                if evidence:
                    with st.expander("View supporting evidence"):
                        if isinstance(evidence, list):
                            for item in evidence:
                                st.markdown(f"- {item}")
                        else:
                            st.write(evidence)

                # Limitations
                limitations = finding.get("limitations", [])

                if limitations:
                    with st.expander("Measurement limitations"):
                        if isinstance(limitations, list):
                            for item in limitations:
                                st.markdown(f"- {item}")
                        else:
                            st.write(limitations)

                # Source citation
                source = finding.get("source_reference")

                if source:
                    st.caption(f"Reference source: {source}")

                confidence = finding.get("confidence", "Not available")

                st.caption(
                    f"Assessment confidence: {confidence}"
                )


# ==========================================================
# 6. MAIN APPLICATION
# ==========================================================

if uploaded_file is None:

    st.info("Upload a squat video to begin.")

    st.markdown(
        """
        **SquatIQ analysis pipeline**

        1. Video validation
        2. Body landmark detection
        3. Candidate repetition detection
        4. Movement measurement
        5. Technique assessment
        6. Annotated video generation
        7. Assessment report export
        """
    )

else:

    st.success(f"Uploaded: {uploaded_file.name}")

    try:

        with tempfile.TemporaryDirectory() as temp_dir:

            temp_dir = Path(temp_dir)

            input_path = temp_dir / uploaded_file.name
            annotated_path = temp_dir / "annotated_video.mp4"

            # --------------------------------------------------
            # STEP 1: SAVE AND VALIDATE VIDEO
            # --------------------------------------------------

            st.header("1. Video validation")

            with open(input_path, "wb") as file:
                file.write(uploaded_file.getbuffer())

            metadata = get_video_metadata(input_path)

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Duration",
                f"{metadata['duration_sec']:.2f} sec"
            )

            col2.metric(
                "Frame rate",
                f"{metadata['fps']:.2f} FPS"
            )

            col3.metric(
                "Resolution",
                f"{metadata['width']} × {metadata['height']}"
            )

            col4.metric(
                "Total frames",
                metadata["frame_count"]
            )

            if metadata["duration_sec"] > MAX_VIDEO_DURATION_SEC:
                st.error(
                    f"Video exceeds the {MAX_VIDEO_DURATION_SEC}-second limit."
                )
                st.stop()

            if metadata["duration_sec"] <= 0:
                st.error("The uploaded video has no valid duration.")
                st.stop()

            st.success("Video validation completed.")

            # --------------------------------------------------
            # STEP 2: POSE ESTIMATION
            # --------------------------------------------------

            st.header("2. Body landmark detection")

            with st.spinner("Detecting body landmarks..."):

                landmarks_df, processing_metadata = process_video(
                    video_path=str(input_path),
                    model_path=str(MODEL_PATH),
                    visibility_threshold=VISIBILITY_THRESHOLD
                )

            if landmarks_df is None or landmarks_df.empty:
                st.error("No body landmarks could be detected.")
                st.stop()

            detected_frames = landmarks_df["frame"].nunique()

            detection_rate = (
                detected_frames / metadata["frame_count"] * 100
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Frames with detected landmarks",
                detected_frames
            )

            col2.metric(
                "Detection coverage",
                f"{detection_rate:.1f}%"
            )

            st.success("Pose estimation completed.")

           
            # --------------------------------------------------
            # STEP 3: REPETITION DETECTION
            # --------------------------------------------------

            st.header("3. Candidate repetition detection")

            with st.spinner("Identifying candidate repetitions..."):

                movement_df, rep_segments_df = detect_repetitions(
                    landmarks_df=landmarks_df,
                    fps=metadata["fps"]
                )

            if rep_segments_df is None or rep_segments_df.empty:

                st.warning(
                    "No candidate repetitions were detected. "
                    "Try a clearer side-view recording."
                )

                st.stop()

            st.success(
                f"{len(rep_segments_df)} candidate repetition(s) detected."
            )

            st.caption(
                "Detected segments are candidate repetitions. "
                "Their start and end positions have not been independently verified."
            )

            st.dataframe(
                rep_segments_df,
                use_container_width=True,
                hide_index=True
            )


            # --------------------------------------------------
            # STEP 4: MOVEMENT METRICS
            # --------------------------------------------------

            st.header("4. Movement measurements")

            with st.spinner("Calculating repetition measurements..."):

                rep_metrics_df = calculate_rep_metrics(
                landmarks_df=landmarks_df,
                rep_segments_df=rep_segments_df,
                fps=metadata["fps"]
            )

            # NEW CODE: Analyse hip movement during ascent
            hip_drive_df = analyze_hip_drive(
                landmarks_df=landmarks_df,
                rep_segments_df=rep_segments_df,
                visibility_threshold=0.60
            )

            st.subheader("Hip Movement During Ascent")
            st.dataframe(hip_drive_df, use_container_width=True)

            if rep_metrics_df is None or rep_metrics_df.empty:

                st.warning(
                    "Movement measurements could not be calculated."
                )

                st.stop()

            st.dataframe(
                rep_metrics_df.round(3),
                use_container_width=True,
                hide_index=True
            )

            # --------------------------------------------------
            # STEP 5: TECHNIQUE ASSESSMENT
            # --------------------------------------------------

            st.header("5. Technique assessment")

            with st.spinner("Generating evidence-based findings..."):

                # Hip-drive analyzer has not yet been modularized.
                # Pass None until that module is implemented.

                report, findings_df = build_assessment(
                skill_path="SquatIQ/skills/squat_technique_skill.json",
                rep_segments_df=rep_segments_df,
                rep_metrics_df=rep_metrics_df,
                hip_drive_df=hip_drive_df
                )

            if findings_df is None or findings_df.empty:

                st.warning("No assessment findings were generated.")
                st.stop()

            st.success("Assessment completed.")

            total_findings = len(findings_df)

            cannot_assess_count = (
                findings_df["status"].astype(str).str.lower()
                == "cannot assess"
            ).sum()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Candidate repetitions",
                len(rep_segments_df)
            )

            col2.metric(
                "Technique findings",
                total_findings
            )

            col3.metric(
                "Cannot assess",
                int(cannot_assess_count)
            )

            display_findings(findings_df)

            # --------------------------------------------------
            # STEP 6: ANNOTATED VIDEO
            # --------------------------------------------------

            st.header("6. Annotated squat video")

            with st.spinner("Generating annotated video..."):

                annotate_video(
                    video_path=str(input_path),
                    output_path=str(annotated_path),
                    landmarks_df=landmarks_df,
                    rep_segments_df=rep_segments_df,
                    rep_metrics_df=rep_metrics_df,
                    visibility_threshold=VISIBILITY_THRESHOLD
                )

            if (
                annotated_path.exists()
                and annotated_path.stat().st_size > 0
            ):

                st.video(str(annotated_path))

                with open(annotated_path, "rb") as video_file:

                    st.download_button(
                        label="Download annotated video",
                        data=video_file.read(),
                        file_name="squatiq_annotated_video.mp4",
                        mime="video/mp4"
                    )

            else:

                st.warning(
                    "The annotated video was not generated successfully."
                )

            # --------------------------------------------------
            # STEP 7: JSON REPORT
            # --------------------------------------------------

            st.header("7. Export assessment report")

            report_payload = {
                "application": "SquatIQ – AI Squat Coach",
                "video_metadata": metadata,
                "processing_metadata": processing_metadata,
                "candidate_repetitions": rep_segments_df.to_dict(
                    orient="records"
                ),
                "movement_metrics": rep_metrics_df.to_dict(
                    orient="records"
                ),
                "assessment": report,
                "findings": findings_df.to_dict(
                    orient="records"
                )
            }

            report_json = json.dumps(
                report_payload,
                indent=4,
                default=str
            )

            st.download_button(
                label="Download assessment report (JSON)",
                data=report_json,
                file_name="squatiq_assessment_report.json",
                mime="application/json"
            )

            st.success("SquatIQ analysis completed.")

    except Exception as error:

        st.error("An error occurred while processing the video.")

        st.exception(error)

        st.info(
            "Check the error details and confirm that the video, "
            "model file and engine modules are available."
        )
