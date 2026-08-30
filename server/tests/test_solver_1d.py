import math

from medflow.solver_1d import solve_linear_1d


def test_solver_runs_on_a_rooted_three_branch_network():
    network = {
        "root_node": 0,
        "nodes": [
            {"id": 0, "terminal_group": None},
            {"id": 1, "terminal_group": None},
            {"id": 2, "terminal_group": "left_arm"},
            {"id": 3, "terminal_group": "right_arm"},
        ],
        "branches": [
            {"id": 0, "start_node": 0, "end_node": 1, "length_mm": 250, "mean_radius_mm": 10, "distal_radius_mm": 8},
            {"id": 1, "start_node": 1, "end_node": 2, "length_mm": 300, "mean_radius_mm": 3.0, "distal_radius_mm": 2.5},
            {"id": 2, "start_node": 1, "end_node": 3, "length_mm": 300, "mean_radius_mm": 3.0, "distal_radius_mm": 2.5},
        ],
    }
    physiology = {
        "heart_rate": 72,
        "height_cm": 168,
        "weight_kg": 62,
        "left_arm_sbp": 118,
        "left_arm_dbp": 72,
        "right_arm_sbp": 121,
        "right_arm_dbp": 74,
        "left_ankle_sbp": 132,
        "left_ankle_dbp": 75,
        "right_ankle_sbp": 130,
        "right_ankle_dbp": 76,
    }
    result = solve_linear_1d(network, physiology, sample_count=64, harmonic_count=10)
    assert result["summary"]["branch_count"] == 3
    assert result["summary"]["terminal_count"] == 2
    assert len(result["waveform"]) == 64
    assert math.isfinite(result["summary"]["central_map_mmhg"])
    assert abs(result["summary"]["cardiac_output_l_min"] - result["inputs"]["cardiac_output_l_min"]) < 0.01
    left_mean = sum(result["branches"]["1"]["flow_in_l_min"]) / 64
    right_mean = sum(result["branches"]["2"]["flow_in_l_min"]) / 64
    root_mean = sum(result["branches"]["0"]["flow_in_l_min"]) / 64
    assert abs(root_mean - left_mean - right_mean) < 1e-3
