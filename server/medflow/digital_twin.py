"""Deterministic engineering demonstration model for the VesselTwin MVP.

This module creates reproducible pressure/flow waveforms and initial Windkessel
parameters from cuff pressures and basic anthropometrics. It is an integration
boundary for a validated 1D solver; its outputs must not be used clinically.
"""

from __future__ import annotations

import math
from typing import Any


def _validate_pressure(sbp: float, dbp: float, site: str) -> None:
    if sbp <= dbp:
        raise ValueError(f"{site}: SBP must be greater than DBP")


def simulate_patient_specific_model(data: dict[str, float], samples: int = 96) -> dict[str, Any]:
    for site in ("left_arm", "right_arm", "left_ankle", "right_ankle"):
        _validate_pressure(data[f"{site}_sbp"], data[f"{site}_dbp"], site)

    arm_sbp = (data["left_arm_sbp"] + data["right_arm_sbp"]) / 2
    arm_dbp = (data["left_arm_dbp"] + data["right_arm_dbp"]) / 2
    pulse_pressure = arm_sbp - arm_dbp
    cbsp = arm_sbp - min(13.0, max(5.0, pulse_pressure * 0.20))
    mean_pressure = arm_dbp + (cbsp - arm_dbp) / 3

    bsa = math.sqrt(data["height_cm"] * data["weight_kg"] / 3600)
    stroke_volume_ml = min(105.0, max(48.0, 37.5 * bsa + 0.42 * pulse_pressure))
    cardiac_output = stroke_volume_ml * data["heart_rate"] / 1000
    cardiac_period = 60 / data["heart_rate"]

    ankle_target = (data["left_ankle_sbp"] + data["right_ankle_sbp"]) / 2
    predicted_ankle = cbsp + pulse_pressure * 0.31
    fit_error = abs(predicted_ankle - ankle_target) / max(1.0, ankle_target) * 100

    waveform: list[dict[str, float]] = []
    for index in range(samples + 1):
        phase = index / samples
        systolic = math.sin(math.pi * min(phase / 0.42, 1.0))
        systolic = max(0.0, systolic) ** 1.55
        notch = 0.10 * math.exp(-22 * (phase - 0.42)) if phase > 0.42 else 0.0
        pressure = arm_dbp + (cbsp - arm_dbp) * systolic + pulse_pressure * notch
        flow_pulse = max(0.0, math.sin(math.pi * min(phase / 0.46, 1.0)))
        reverse = -0.08 * math.sin(math.pi * (phase - 0.46) / 0.13) if 0.46 < phase < 0.59 else 0.0
        waveform.append({
            "phase": round(phase, 4),
            "time_s": round(phase * cardiac_period, 4),
            "pressure_mmhg": round(pressure, 2),
            "flow_l_min": round((flow_pulse + reverse) * cardiac_output * 2.05, 3),
        })

    outlet_names = ["left_arm", "right_arm", "left_leg", "right_leg", "head_neck", "visceral"]
    flow_fractions = [0.055, 0.055, 0.17, 0.17, 0.15, 0.40]
    windkessel = []
    for name, fraction in zip(outlet_names, flow_fractions, strict=True):
        branch_flow_ml_s = max(0.1, cardiac_output * 1000 / 60 * fraction)
        total_resistance = max(0.01, (mean_pressure - 5.0) / branch_flow_ml_s)
        proximal = total_resistance * 0.18
        distal = total_resistance - proximal
        compliance = 1.15 / max(distal, 0.01)
        windkessel.append({
            "outlet": name,
            "flow_fraction": fraction,
            "r_prox_mmhg_s_ml": round(proximal, 4),
            "c_ml_mmhg": round(compliance, 4),
            "r_dist_mmhg_s_ml": round(distal, 4),
        })

    return {
        "model_scope": "engineering_demo_not_clinically_validated",
        "model_version": "engineering-demo-v1",
        "estimated_cbsp_mmhg": round(cbsp, 2),
        "estimated_cardiac_output_l_min": round(cardiac_output, 3),
        "estimated_stroke_volume_ml": round(stroke_volume_ml, 2),
        "mean_arterial_pressure_mmhg": round(mean_pressure, 2),
        "pulse_pressure_mmhg": round(pulse_pressure, 2),
        "boundary_fit_error_percent": round(fit_error, 3),
        "cardiac_period_s": round(cardiac_period, 4),
        "waveform": waveform,
        "windkessel_outlets": windkessel,
        "warnings": [
            "MVP engineering estimate; not a clinical measurement.",
            "Replace this module with a validated 1D solver before scientific inference.",
        ],
    }
