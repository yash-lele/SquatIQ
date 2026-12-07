# SquatIQ – AI Squat Coach

## Overview

SquatIQ is a prototype AI-powered squat analysis application that processes side-view barbell squat videos and provides structured, evidence-based technique feedback.

The application uses computer vision to detect body landmarks, identify candidate repetitions, calculate movement measurements, and generate a structured assessment report.

## Key Features

- Upload and process squat videos.
- Detect human body landmarks using MediaPipe Pose Landmarker.
- Identify candidate squat repetitions.
- Calculate rep-level movement metrics, including knee angle, torso inclination, and movement duration.
- Analyse hip movement during ascent.
- Generate structured findings against a reusable squat technique assessment skill.
- Display annotated video and assessment results.

## Technology Stack

- Python
- Streamlit
- MediaPipe
- OpenCV
- NumPy
- Pandas
- SciPy

## Project Structure

```text
SquatIQ/
├── app.py
├── requirements.txt
├── engine/
├── skills/
│   └── squat_technique_skill.json
├── assets/
│   └── pose_landmarker_lite.task
└── outputs/
```

## Setup Instructions

1. Clone this repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Ensure the MediaPipe Pose Landmarker model is available at:

```text
assets/pose_landmarker_lite.task
```

4. Run the application:

```bash
streamlit run app.py
```

## Assessment Approach

The technique assessment rules are maintained separately in `skills/squat_technique_skill.json`.

The assessment engine distinguishes between:

- Measured evidence
- Partially measured evidence
- Evidence that is unavailable

It uses three assessment statuses:

- Meets standard
- Does not meet standard
- Cannot assess

The system avoids assigning technique verdicts when the available video evidence is insufficient.

## Current Limitations

- Analysis is based on 2D side-view pose landmarks.
- Repetition detection uses heuristic movement analysis.
- Squat depth cannot be conclusively assessed because the required anatomical reference points are not fully detected.
- Knee tracking and stance width require additional camera angles.
- Barbell tracking and bar placement assessment are not fully implemented.
- Hip movement measurements use normalised image coordinates, not physical distances.
- The assessment pipeline has been tested on a limited sample and is not a clinically or professionally validated coaching system.

## Development Notes

This is a time-boxed prototype developed to demonstrate a computer-vision-based movement analysis workflow, reusable assessment rules, explainability, and uncertainty-aware reporting.

The implementation prioritises transparent measurements and cautious assessments over unsupported pass/fail conclusions.
