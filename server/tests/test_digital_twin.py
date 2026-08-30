from medflow.digital_twin import simulate_patient_specific_model


PHYSIOLOGY = {
    "heart_rate": 72,
    "height_cm": 165,
    "weight_kg": 58,
    "left_arm_sbp": 118,
    "left_arm_dbp": 72,
    "right_arm_sbp": 121,
    "right_arm_dbp": 74,
    "left_ankle_sbp": 132,
    "left_ankle_dbp": 75,
    "right_ankle_sbp": 130,
    "right_ankle_dbp": 76,
}


def test_demo_solver_is_deterministic_and_scoped():
    first = simulate_patient_specific_model(PHYSIOLOGY)
    second = simulate_patient_specific_model(PHYSIOLOGY)
    assert first == second
    assert first["model_scope"] == "engineering_demo_not_clinically_validated"
    assert 80 < first["estimated_cbsp_mmhg"] < 140
    assert 2.5 < first["estimated_cardiac_output_l_min"] < 10
    assert len(first["waveform"]) == 97
    assert len(first["windkessel_outlets"]) == 6


def test_invalid_pressure_pair_is_rejected():
    invalid = dict(PHYSIOLOGY)
    invalid["left_arm_sbp"] = 70
    invalid["left_arm_dbp"] = 80
    try:
        simulate_patient_specific_model(invalid)
        raise AssertionError("invalid pressure pair should fail")
    except ValueError as exc:
        assert "left_arm" in str(exc)
