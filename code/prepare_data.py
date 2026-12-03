"""Recreate the clean and feature-engineered versions of the supplied data."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA = Path(__file__).resolve().parents[1] / "data"
RENAMES = {
    "Timestamp (s)": "timestamp_s", "Participant_ID": "participant_id",
    "Age (yrs)": "age_yrs", "Gender": "gender", "Height (cm)": "height_cm",
    "Weight (kg)": "weight_kg", "BMI (kg/m²)": "bmi", "Obesity_Class": "obesity_class",
    "Body_Fat_%": "body_fat_pct", "Waist_Circumference (cm)": "waist_circ_cm",
    "Rehab_Week": "rehab_week", "Sensor_ID": "sensor_id", "Body_Segment": "body_segment",
    **{f"Quaternion_{axis}": f"quat_{axis}" for axis in "wxyz"},
    **{f"Gyro_{axis} (°/s)": f"gyro_{axis.lower()}_deg_s" for axis in "XYZ"},
    **{f"Accel_{axis} (m/s²)": f"accel_{axis.lower()}_m_s2" for axis in "XYZ"},
    "Joint_Angle (°)": "joint_angle_deg", "Angular_Velocity (°/s)": "angular_velocity_deg_s",
    "Stride_Time (s)": "stride_time_s", "Step_Length (cm)": "step_length_cm",
    "Motion_Smoothness (Jerk, m/s³)": "jerk_m_s3", "Energy_Expenditure (kJ)": "energy_expenditure_kj",
    "Feedback_Error (%)": "feedback_error_pct", "Deviation_Level": "deviation_level",
    "Performance_Label": "performance_label", "Feedback_Action": "feedback_action",
}


def clean_data(raw):
    clean = raw.rename(columns=RENAMES, errors="raise")
    clean["obesity_class_ord"] = clean["obesity_class"].map({"Normal": 0, "Class I": 1, "Class II": 2, "Class III": 3})
    clean["gender_binary"] = clean["gender"].map({"F": 0, "M": 1})
    if clean.isna().any().any() or (clean[["height_cm", "stride_time_s"]] <= 0).any().any():
        raise ValueError("Expected complete data with positive heights and stride times.")
    return clean


def add_features(clean):
    engineered = clean.copy()
    # Preserve the original formulas so fixed-model comparisons use the same inputs.
    for sensor, units in (("accel", "m_s2"), ("gyro", "deg_s")):
        axes = [f"{sensor}_{axis}_{units}" for axis in "xyz"]
        engineered[f"{sensor}_magnitude_{units}"] = np.sqrt((clean[axes] ** 2).sum(axis=1))
    engineered["gait_speed_cm_s"] = clean["step_length_cm"] / clean["stride_time_s"]
    engineered["posture_stability_index"] = clean["joint_angle_deg"] / (clean["angular_velocity_deg_s"] + 1e-6)
    engineered["normalized_jerk"] = clean["jerk_m_s3"] / (engineered["accel_magnitude_m_s2"] + 1e-6)
    engineered["kinetic_energy_proxy"] = clean["weight_kg"] * engineered["gyro_magnitude_deg_s"] ** 2

    # Clip the pitch term to the valid arcsine domain before converting to degrees.
    real, roll, pitch, yaw = (clean[f"quat_{axis}"] for axis in "wxyz")
    engineered["euler_roll_deg"] = np.arctan2(2 * (real * roll + pitch * yaw), 1 - 2 * (roll * roll + pitch * pitch)) * 180 / np.pi
    engineered["euler_pitch_deg"] = np.arcsin(np.clip(2 * (real * pitch - yaw * roll), -1, 1)) * 180 / np.pi
    engineered["euler_yaw_deg"] = np.arctan2(2 * (real * yaw + roll * pitch), 1 - 2 * (pitch * pitch + yaw * yaw)) * 180 / np.pi
    engineered["performance_label_encoded"] = clean["performance_label"].map({"Optimal": 0, "Slight Deviation": 1, "Deviation": 2})
    if engineered["performance_label_encoded"].isna().any():
        raise ValueError("Unexpected posture label.")
    return engineered


def main():
    raw = pd.read_csv(DATA / "Rehab_Sensor_Data.csv")
    clean = clean_data(raw)
    engineered = add_features(clean)
    clean.to_csv(DATA / "Rehab_Sensor_Data_Cleaned.csv", index=False)
    engineered.to_csv(DATA / "Rehab_Sensor_Data_Features_Engineered.csv", index=False)


if __name__ == "__main__":
    main()
