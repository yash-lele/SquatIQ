
import json
from datetime import datetime, timezone

import pandas as pd


# ==========================================================
# 1. LOAD AND VALIDATE SKILL
# ==========================================================

def load_skill(skill_path):

    with open(skill_path, "r") as file:
        skill = json.load(file)

    required_keys = [
        "skill_name",
        "allowed_statuses",
        "criteria",
        "output_schema"
    ]

    for key in required_keys:
        if key not in skill:
            raise ValueError(
                f"Skill file missing required key: {key}"
            )

    if not isinstance(skill["criteria"], list):
        raise ValueError("Skill criteria must be a list.")

    return skill


# ==========================================================
# 2. SAFE METRIC EXTRACTION
# ==========================================================

def get_metric(metrics, column):

    if metrics is None:
        return None

    try:
        value = metrics.get(column)

        if value is None or pd.isna(value):
            return None

        return float(value)

    except (TypeError, ValueError, AttributeError):
        return None


def get_drive_metric(hip_drive_row, column):

    if hip_drive_row is None:
        return None

    try:
        value = hip_drive_row[column]

        if value is None or pd.isna(value):
            return None

        return float(value)

    except (KeyError, TypeError, ValueError, AttributeError):
        return None


# ==========================================================
# 3. EVIDENCE CLASSIFICATION
# ==========================================================

def get_evidence_state(criterion_id, result):

    measurement = result.get("measurement", {})

    if not isinstance(measurement, dict) or not measurement:
        return "not available"

    valid_values = [
        value for value in measurement.values()
        if value is not None
    ]

    if not valid_values:
        return "not available"

    # Some evidence exists, but it cannot establish
    # the complete technique criterion.
    if criterion_id in ["SQ01", "SQ04", "SQ05"]:
        return "partially measured"

    return "not available"


# ==========================================================
# 4. STATUS DECISION
# ==========================================================

def determine_status(criterion_id, result, allowed_statuses):

    """
    Return a technique status only when the evidence supports it.

    The current CV pipeline does not yet provide complete,
    validated evidence for any of the ten criteria.

    Therefore, the correct current status is cannot assess.

    This function is separated from measurement generation so
    future validated detection logic can be added independently.
    """

    if "cannot assess" not in allowed_statuses:
        raise ValueError(
            "Skill JSON must include 'cannot assess' "
            "in allowed_statuses."
        )

    # SQ01: Hip displacement and knee angle do not identify
    # the top of the patella.
    #
    # SQ04: Torso inclination is estimated, but back flatness
    # cannot be verified and no numerical pass/fail tolerance
    # is defined in the reference.
    #
    # SQ05: Hip trajectory is measured in 2D, but no validated
    # tolerance for forward movement is defined.
    #
    # SQ02, SQ03, SQ06-SQ10: Required evidence is unavailable
    # or insufficient in the current implementation.

    return "cannot assess"


# ==========================================================
# 5. CRITERION-SPECIFIC EVIDENCE
# ==========================================================

def build_criterion_result(
    criterion_id,
    metrics,
    hip_drive_row=None
):

    measurement = {}
    evidence = []
    limitations = []

    observation = (
        "No criterion-specific measurement is currently available."
    )

    explanation = (
        "The current video-processing pipeline does not provide "
        "enough criterion-specific evidence for a reliable verdict."
    )

    feedback = (
        "Record a clearer view showing the body parts "
        "needed to evaluate this criterion."
    )

    # ------------------------------------------------------
    # SQ01: SQUAT DEPTH
    # ------------------------------------------------------

    if criterion_id == "SQ01":

        hip = get_metric(
            metrics,
            "hip_vertical_displacement"
        )

        knee = get_metric(
            metrics,
            "knee_angle_deg"
        )

        measurement = {
            "hip_vertical_displacement_normalized": hip,
            "knee_angle_deg": knee
        }

        evidence = [
            "Hip landmark vertical displacement",
            "Estimated hip-knee-ankle angle"
        ]

        observation = (
            "The system measured hip movement and an estimated "
            "knee angle at the candidate bottom position."
        )

        explanation = (
            "The reference defines full squat depth using the "
            "position of the hip joint relative to the top of "
            "the patella. The current pose model detects a knee "
            "landmark, not the top of the patella. The available "
            "measurements cannot confirm the required depth."
        )

        feedback = (
            "Record a clear side view where the hip joint and "
            "the top of the kneecap are visible. A coach or "
            "reviewer should verify the depth."
        )

        limitations = [
            "The detected knee landmark is not the top of the patella.",
            "Hip displacement is normalized image movement, not centimetres.",
            "Knee angle alone cannot confirm squat depth.",
            "Camera perspective can affect apparent joint positions."
        ]

    # ------------------------------------------------------
    # SQ02: STANCE WIDTH AND TOE ANGLE
    # ------------------------------------------------------

    elif criterion_id == "SQ02":

        observation = (
            "Stance width and toe angle have not been measured."
        )

        explanation = (
            "The reference describes heels approximately shoulder "
            "width apart and toes pointed out at about 30 degrees. "
            "The current side-view pose pipeline cannot reliably "
            "measure these positions."
        )

        feedback = (
            "Use a front or elevated oblique camera angle to show "
            "both feet and the stance position."
        )

        evidence = []

        limitations = [
            "Side view is insufficient for reliable stance-width assessment.",
            "Toe angle is not currently calculated.",
            "Both feet need to be visible for this assessment."
        ]

    # ------------------------------------------------------
    # SQ03: KNEE TRACKING
    # ------------------------------------------------------

    elif criterion_id == "SQ03":

        observation = (
            "Knee tracking relative to foot direction has not been evaluated."
        )

        explanation = (
            "The reference describes the knees tracking in a direction "
            "parallel to the feet. The current side-view recording does "
            "not provide reliable evidence of this alignment."
        )

        feedback = (
            "Record a front or oblique view showing both knees "
            "and feet throughout the squat."
        )

        limitations = [
            "Knee tracking is not reliably assessable from the current side view.",
            "No knee-to-foot alignment analysis is implemented."
        ]

    # ------------------------------------------------------
    # SQ04: BACK ANGLE
    # ------------------------------------------------------

    elif criterion_id == "SQ04":

        torso = get_metric(
            metrics,
            "torso_inclination_deg"
        )

        measurement = {
            "torso_inclination_deg": torso
        }

        evidence = [
            "2D shoulder-to-hip line inclination relative to vertical"
        ]

        if torso is not None:

            observation = (
                f"The estimated torso inclination at the candidate "
                f"bottom is {torso:.2f} degrees relative to vertical."
            )

        else:

            observation = (
                "Torso inclination could not be calculated."
            )

        explanation = (
            "The reference describes the back as inclined at about "
            "45 degrees at the bottom and as flat as possible. "
            "The current system estimates the shoulder-to-hip line "
            "in a 2D image. It cannot establish whether the back "
            "maintains the flat position described in the reference. "
            "The reference does not define a numerical pass/fail "
            "tolerance for this measurement."
        )

        feedback = (
            "Review the annotated bottom position and check whether "
            "the back maintains the flat position described in "
            "the reference. Treat the angle as an estimate, "
            "not a technique score."
        )

        limitations = [
            "The shoulder-to-hip line is not a direct measurement of spinal shape.",
            "Camera perspective and body rotation can affect the estimate.",
            "The measurement is not calibrated to a physical angle.",
            "No numerical pass/fail tolerance is defined."
        ]

    # ------------------------------------------------------
    # SQ05: HIP DRIVE
    # ------------------------------------------------------

    elif criterion_id == "SQ05":

        hip = get_metric(
            metrics,
            "hip_vertical_displacement"
        )

        descent = get_metric(
            metrics,
            "descent_duration_sec"
        )

        ascent = get_metric(
            metrics,
            "ascent_duration_sec"
        )

        upward = get_drive_metric(
            hip_drive_row,
            "upward_displacement"
        )

        forward = get_drive_metric(
            hip_drive_row,
            "forward_relative_displacement"
        )

        foot_drift = get_drive_metric(
            hip_drive_row,
            "foot_reference_drift"
        )

        measurement = {
            "hip_vertical_displacement_normalized": hip,
            "descent_duration_sec": descent,
            "ascent_duration_sec": ascent,
            "upward_displacement_normalized": upward,
            "forward_relative_displacement_normalized": forward,
            "foot_reference_drift_normalized": foot_drift
        }

        evidence = [
            "Hip vertical displacement",
            "Descent duration",
            "Ascent duration",
            "Hip movement relative to foot reference",
            "Foot reference drift"
        ]

        if upward is not None and forward is not None:

            observation = (
                f"During ascent, the hip showed an upward "
                f"displacement of {upward:.4f} and a forward-relative "
                f"displacement of {forward:.4f} normalized image units."
            )

            if foot_drift is not None:

                observation += (
                    f" Foot reference drift was {foot_drift:.4f}."
                )

        else:

            observation = (
                "Hip displacement and movement timing were measured, "
                "but detailed hip trajectory measurements are unavailable."
            )

        explanation = (
            "The reference instructs the lifter to drive the hips "
            "straight up rather than forward during ascent. The "
            "system measures 2D movement relative to a foot reference, "
            "but camera perspective, body rotation and landmark "
            "movement can affect these measurements. The reference "
            "does not define a numerical tolerance for forward movement."
        )

        feedback = (
            "Review the annotated ascent and observe whether the hips "
            "rise while maintaining the intended balance over the feet. "
            "These measurements are observations, not a technique score."
        )

        limitations = [
            "Measurements are normalized 2D image coordinates.",
            "Forward-relative displacement is not a calibrated physical distance.",
            "Foot reference drift can affect relative movement estimates.",
            "No validated threshold for acceptable forward displacement exists.",
            "The full movement pattern requires visual validation."
        ]

    # ------------------------------------------------------
    # SQ06: EYE GAZE
    # ------------------------------------------------------

    elif criterion_id == "SQ06":

        observation = (
            "Eye gaze direction has not been measured."
        )

        explanation = (
            "The reference instructs the lifter to look at a point "
            "on the floor approximately 4–5 feet in front. The "
            "current system does not analyse eye direction. A head "
            "landmark alone would not establish actual eye gaze."
        )

        feedback = (
            "Review head and gaze direction visually. Dedicated "
            "head-pose and gaze analysis would be required for "
            "automated assessment."
        )

        limitations = [
            "Actual eye gaze is not detected.",
            "Head orientation is not equivalent to eye direction.",
            "The current model does not identify the floor focus point."
        ]

    # ------------------------------------------------------
    # SQ07: BAR PLACEMENT
    # ------------------------------------------------------

    elif criterion_id == "SQ07":

        observation = (
            "Bar placement relative to the scapular spine has not been measured."
        )

        explanation = (
            "The reference places the bar just below the spine of "
            "the scapula. The current pose model does not identify "
            "the barbell or the scapular spine."
        )

        feedback = (
            "Record a clear view of the upper back and bar position "
            "if this criterion is to be reviewed."
        )

        limitations = [
            "Barbell detection is not implemented.",
            "Scapular spine position is not identified.",
            "The upper back may be obscured by the bar or plates."
        ]

    # ------------------------------------------------------
    # SQ08: BAR PATH RELATIVE TO MIDFOOT
    # ------------------------------------------------------

    elif criterion_id == "SQ08":

        observation = (
            "Barbell position relative to the midfoot has not been measured."
        )

        explanation = (
            "The reference describes maintaining the bar over "
            "the middle of the foot. The current pose model tracks "
            "body landmarks but does not detect the barbell or "
            "calculate its path relative to the midfoot."
        )

        feedback = (
            "Keep the barbell and feet fully visible in the recording. "
            "Barbell detection and tracking are not yet implemented."
        )

        limitations = [
            "No barbell detection or tracking is implemented.",
            "Barbell path relative to the midfoot is unavailable.",
            "The midfoot reference position is not calculated."
        ]

    # ------------------------------------------------------
    # SQ09: FOOT CONTACT
    # ------------------------------------------------------

    elif criterion_id == "SQ09":

        observation = (
            "Continuous foot contact with the floor has not been confirmed."
        )

        explanation = (
            "The reference describes the feet as flat on the floor. "
            "The current pipeline detects heel and foot landmarks, "
            "but landmark positions alone cannot prove continuous "
            "contact between the foot and the floor."
        )

        feedback = (
            "Keep the full foot and floor visible throughout the "
            "movement for visual review."
        )

        limitations = [
            "Landmark detection does not prove plantar contact.",
            "No automated foot-contact detection is implemented.",
            "A 2D foot landmark cannot establish full sole contact."
        ]

    # ------------------------------------------------------
    # SQ10: SAFE RACKING
    # ------------------------------------------------------

    elif criterion_id == "SQ10":

        observation = (
            "Rack setup and racking movement have not been evaluated."
        )

        explanation = (
            "The reference describes safe unracking and returning "
            "the bar to the rack by moving forward to the uprights. "
            "The current analysis focuses on squat repetitions and "
            "does not detect rack setup or racking movement."
        )

        feedback = (
            "Include the rack, setup and return-to-rack movement "
            "if you want this criterion reviewed."
        )

        limitations = [
            "Rack and racking movement are not analysed.",
            "Rack height is not measured.",
            "The video may not include the complete setup and return."
        ]

    # ------------------------------------------------------
    # UNKNOWN CRITERION
    # ------------------------------------------------------

    else:

        observation = (
            "No criterion-specific measurement is currently available."
        )

        explanation = (
            "The current pipeline does not provide sufficient "
            "evidence for this criterion."
        )

        feedback = (
            "Record a clearer view showing the body parts "
            "required for this criterion."
        )

        limitations = [
            "Criterion-specific detection is not implemented or is insufficient."
        ]

    return {
        "measurement": measurement,
        "evidence": evidence,
        "observation": observation,
        "explanation": explanation,
        "feedback": feedback,
        "limitations": limitations
    }


# ==========================================================
# 6. BUILD ASSESSMENT REPORT
# ==========================================================

def build_assessment(
    skill_path,
    rep_segments_df,
    rep_metrics_df,
    hip_drive_df=None
):

    skill = load_skill(skill_path)

    allowed_statuses = skill["allowed_statuses"]

    findings = []

    # Validate input tables
    if rep_segments_df is None or rep_segments_df.empty:
        raise ValueError("No candidate repetitions supplied.")

    if rep_metrics_df is None or rep_metrics_df.empty:
        raise ValueError("No repetition metrics supplied.")

    if "rep_number" not in rep_segments_df.columns:
        raise ValueError("Rep segments missing rep_number.")

    if "rep_number" not in rep_metrics_df.columns:
        raise ValueError("Rep metrics missing rep_number.")

    metrics_by_rep = {
        int(row["rep_number"]): row
        for _, row in rep_metrics_df.iterrows()
    }

    # Process each candidate repetition
    for _, rep in rep_segments_df.iterrows():

        rep_number = int(rep["rep_number"])

        metrics = metrics_by_rep.get(rep_number)

        # Candidate bottom timestamp
        timestamp = None

        if "bottom_time" in rep.index:

            try:
                timestamp = float(rep["bottom_time"])
            except (TypeError, ValueError):
                timestamp = None

        # Process every skill criterion
        for criterion in skill["criteria"]:

            criterion_id = criterion["id"]

            # Find optional hip-drive measurement row
            hip_drive_row = None

            if (
                criterion_id == "SQ05"
                and hip_drive_df is not None
                and not hip_drive_df.empty
                and "rep_number" in hip_drive_df.columns
            ):

                matching = hip_drive_df[
                    hip_drive_df["rep_number"] == rep_number
                ]

                if not matching.empty:
                    hip_drive_row = matching.iloc[0]

            # Generate evidence
            result = build_criterion_result(
                criterion_id=criterion_id,
                metrics=metrics,
                hip_drive_row=hip_drive_row
            )

            # Classify evidence
            evidence_state = get_evidence_state(
                criterion_id,
                result
            )

            # Determine status separately from measurements
            status = determine_status(
                criterion_id,
                result,
                allowed_statuses
            )

            finding = {

                "rep_number": rep_number,

                "criterion_id": criterion_id,

                "criterion_name": criterion.get(
                    "name",
                    criterion_id
                ),

                "status": status,

                "evidence_state": evidence_state,

                "source_reference": criterion.get(
                    "source_reference"
                ),

                "timestamp_sec": timestamp,

                "measurement": result["measurement"],

                "observation": result["observation"],

                "explanation": result["explanation"],

                "feedback": result["feedback"],

                "evidence": result["evidence"],

                "confidence": "low",

                "measurement_confidence": (
                    "Not independently calibrated"
                ),

                "status_reason": (
                    "Insufficient validated evidence for a "
                    "technique verdict."
                ),

                "limitations": result["limitations"]
            }

            findings.append(finding)

    # ======================================================
    # 7. FINAL REPORT
    # ======================================================

    findings_df = pd.DataFrame(findings)

    status_counts = (
        findings_df["status"]
        .value_counts()
        .to_dict()
    )

    evidence_counts = (
        findings_df["evidence_state"]
        .value_counts()
        .to_dict()
    )

    report = {

        "application": "SquatIQ - AI Squat Coach",

        "skill_name": skill["skill_name"],

        "skill_version": skill.get("version"),

        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "analysis_scope": {

            "view": "side",

            "candidate_repetitions": len(
                rep_segments_df
            ),

            "criteria_count": len(
                skill["criteria"]
            ),

            "assessment_policy": (
                "Evidence-led observations. No technique verdicts "
                "without sufficient criterion-specific evidence."
            )
        },

        "summary": {

            "total_findings": len(findings_df),

            "status_counts": status_counts,

            "evidence_state_counts": evidence_counts
        },

        "findings": findings
    }

    return report, findings_df
