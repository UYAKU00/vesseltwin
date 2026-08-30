"""Linearized 1D arterial-network solver with Windkessel outlets.

The solver uses the frequency-domain transmission-line form of the linearized
1D continuity and momentum equations. Each image-derived branch contributes
distributed inertia, viscous resistance and wall compliance. Junction pressure
is continuous and branch flows satisfy conservation. Terminal loads use a
resistance-compliance Windkessel boundary.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


MMHG_TO_PA = 133.322368
PA_TO_MMHG = 1.0 / MMHG_TO_PA


def _parallel(values: list[complex]) -> complex:
    usable = [value for value in values if abs(value) > 1e-18]
    if not usable:
        return complex(1e18, 0.0)
    return 1.0 / sum(1.0 / value for value in usable)


def _map_pressure(sbp: float, dbp: float) -> float:
    if sbp <= dbp:
        raise ValueError("SBP must be greater than DBP")
    return dbp + (sbp - dbp) / 3.0


def _estimate_cardiac_output(physiology: dict[str, float]) -> float:
    arm_sbp = (
        physiology["left_arm_sbp"] + physiology["right_arm_sbp"]
    ) / 2.0
    arm_dbp = (
        physiology["left_arm_dbp"] + physiology["right_arm_dbp"]
    ) / 2.0
    pulse_pressure = arm_sbp - arm_dbp
    bsa = math.sqrt(
        physiology["height_cm"] * physiology["weight_kg"] / 3600.0
    )
    stroke_volume_ml = min(
        105.0,
        max(48.0, 37.5 * bsa + 0.42 * pulse_pressure),
    )
    return stroke_volume_ml * physiology["heart_rate"] / 1000.0


def _default_inflow(
    sample_count: int,
    heart_rate: float,
    cardiac_output_l_min: float,
) -> Any:
    import numpy as np

    phase = np.arange(sample_count, dtype=np.float64) / sample_count
    systolic_fraction = min(0.48, max(0.30, 0.40 - (heart_rate - 70) * 0.0007))
    shape = np.zeros(sample_count, dtype=np.float64)
    active = phase < systolic_fraction
    local = phase[active] / systolic_fraction
    shape[active] = np.sin(np.pi * local) ** 1.65
    reverse = (phase >= systolic_fraction) & (phase < systolic_fraction + 0.08)
    reverse_phase = (
        phase[reverse] - systolic_fraction
    ) / 0.08
    shape[reverse] = -0.035 * np.sin(np.pi * reverse_phase)
    shape -= min(float(shape.min()), 0.0) * 0.15
    shape /= max(float(shape.mean()), 1e-12)
    mean_flow_m3_s = cardiac_output_l_min / 60.0 / 1000.0
    return shape * mean_flow_m3_s


def _resample_shape(values: list[float], sample_count: int) -> Any:
    import numpy as np

    raw = np.asarray(values, dtype=np.float64)
    if raw.ndim != 1 or raw.size < 8:
        raise ValueError("inflow_shape must contain at least 8 samples")
    source = np.linspace(0.0, 1.0, raw.size, endpoint=False)
    target = np.linspace(0.0, 1.0, sample_count, endpoint=False)
    periodic_source = np.concatenate([source, [1.0]])
    periodic_values = np.concatenate([raw, [raw[0]]])
    output = np.interp(target, periodic_source, periodic_values)
    output -= min(float(output.min()), 0.0) * 0.15
    output /= max(float(output.mean()), 1e-12)
    return output


def _terminal_targets(physiology: dict[str, float]) -> dict[str, float]:
    arm_mean = _map_pressure(
        (
            physiology["left_arm_sbp"]
            + physiology["right_arm_sbp"]
        ) / 2,
        (
            physiology["left_arm_dbp"]
            + physiology["right_arm_dbp"]
        ) / 2,
    )
    return {
        "left_arm": _map_pressure(
            physiology["left_arm_sbp"],
            physiology["left_arm_dbp"],
        ),
        "right_arm": _map_pressure(
            physiology["right_arm_sbp"],
            physiology["right_arm_dbp"],
        ),
        "left_leg": _map_pressure(
            physiology["left_ankle_sbp"],
            physiology["left_ankle_dbp"],
        ),
        "right_leg": _map_pressure(
            physiology["right_ankle_sbp"],
            physiology["right_ankle_dbp"],
        ),
        "head_neck": arm_mean,
        "visceral_or_other": arm_mean,
    }


def _prepare_network(
    network: dict[str, Any],
    *,
    blood_density_kg_m3: float,
    blood_viscosity_pa_s: float,
    young_modulus_pa: float,
    wall_thickness_ratio: float,
    wall_thickness_floor_m: float,
) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    nodes = {
        int(node["id"]): dict(node)
        for node in network["nodes"]
    }
    branches = []
    for item in network["branches"]:
        branch = dict(item)
        radius_m = max(float(branch["mean_radius_mm"]) / 1000.0, 0.0002)
        length_m = max(float(branch["length_mm"]) / 1000.0, 0.0005)
        wall_m = max(
            wall_thickness_floor_m,
            wall_thickness_ratio * radius_m,
        )
        area_m2 = math.pi * radius_m**2
        resistance_per_m = (
            8.0 * blood_viscosity_pa_s / (math.pi * radius_m**4)
        )
        inertance_per_m = blood_density_kg_m3 / area_m2
        compliance_per_m = (
            2.0 * math.pi * radius_m**3
            / (young_modulus_pa * wall_m)
        )
        wave_speed = math.sqrt(
            1.0 / (inertance_per_m * compliance_per_m)
        )
        branch.update({
            "radius_m": radius_m,
            "length_m": length_m,
            "wall_thickness_m": wall_m,
            "area_m2": area_m2,
            "resistance_per_m": resistance_per_m,
            "inertance_per_m": inertance_per_m,
            "compliance_per_m": compliance_per_m,
            "wave_speed_m_s": wave_speed,
        })
        branches.append(branch)
    return branches, nodes


def _make_outlets(
    branches: list[dict[str, Any]],
    nodes: dict[int, dict[str, Any]],
    physiology: dict[str, float],
    cardiac_output_l_min: float,
    venous_pressure_mmhg: float,
    windkessel_tau_s: float,
) -> dict[int, dict[str, float | str]]:
    start_nodes = {int(branch["start_node"]) for branch in branches}
    end_nodes = {int(branch["end_node"]) for branch in branches}
    terminal_nodes = sorted(end_nodes - start_nodes)
    if not terminal_nodes:
        raise ValueError("network has no terminal nodes")
    incoming = {
        int(branch["end_node"]): branch
        for branch in branches
    }
    weights = {
        node_id: max(
            float(incoming[node_id]["distal_radius_mm"]),
            0.2,
        ) ** 2.7
        for node_id in terminal_nodes
    }
    weight_sum = sum(weights.values())
    total_flow_m3_s = cardiac_output_l_min / 60.0 / 1000.0
    targets = _terminal_targets(physiology)
    outlets: dict[int, dict[str, float | str]] = {}
    for node_id in terminal_nodes:
        group = str(
            nodes.get(node_id, {}).get("terminal_group")
            or "visceral_or_other"
        )
        target_map = targets.get(group, targets["visceral_or_other"])
        fraction = weights[node_id] / weight_sum
        mean_flow = max(total_flow_m3_s * fraction, 1e-10)
        resistance = (
            (target_map - venous_pressure_mmhg)
            * MMHG_TO_PA
            / mean_flow
        )
        compliance = windkessel_tau_s / max(resistance, 1e-12)
        outlets[node_id] = {
            "terminal_group": group,
            "flow_fraction": fraction,
            "target_map_mmhg": target_map,
            "resistance_pa_s_m3": resistance,
            "compliance_m3_pa": compliance,
        }
    return outlets


def solve_linear_1d(
    network: dict[str, Any],
    physiology: dict[str, float],
    *,
    inflow_shape: list[float] | None = None,
    cardiac_output_l_min: float | None = None,
    sample_count: int = 128,
    harmonic_count: int = 16,
    blood_density_kg_m3: float = 1060.0,
    blood_viscosity_pa_s: float = 0.004,
    young_modulus_pa: float = 400_000.0,
    wall_thickness_ratio: float = 0.10,
    wall_thickness_floor_m: float = 0.0002,
    venous_pressure_mmhg: float = 5.0,
    windkessel_tau_s: float = 1.15,
) -> dict[str, Any]:
    import numpy as np

    if sample_count < 32 or sample_count & (sample_count - 1):
        raise ValueError("sample_count must be a power of two and at least 32")
    heart_rate = float(physiology["heart_rate"])
    if not 30 <= heart_rate <= 220:
        raise ValueError("heart_rate is outside the supported range")
    cardiac_output_l_min = (
        float(cardiac_output_l_min)
        if cardiac_output_l_min is not None
        else _estimate_cardiac_output(physiology)
    )
    branches, nodes = _prepare_network(
        network,
        blood_density_kg_m3=blood_density_kg_m3,
        blood_viscosity_pa_s=blood_viscosity_pa_s,
        young_modulus_pa=young_modulus_pa,
        wall_thickness_ratio=wall_thickness_ratio,
        wall_thickness_floor_m=wall_thickness_floor_m,
    )
    outlets = _make_outlets(
        branches,
        nodes,
        physiology,
        cardiac_output_l_min,
        venous_pressure_mmhg,
        windkessel_tau_s,
    )
    root_node = int(network["root_node"])
    children_by_node: dict[int, list[int]] = {}
    branch_by_id: dict[int, dict[str, Any]] = {}
    for index, branch in enumerate(branches):
        branch_id = int(branch.get("id", index))
        branch["solver_id"] = branch_id
        branch_by_id[branch_id] = branch
        children_by_node.setdefault(
            int(branch["start_node"]),
            [],
        ).append(branch_id)
    root_branches = children_by_node.get(root_node, [])
    if not root_branches:
        raise ValueError("root node has no outgoing branch")

    period_s = 60.0 / heart_rate
    if inflow_shape is None:
        inflow = _default_inflow(
            sample_count,
            heart_rate,
            cardiac_output_l_min,
        )
    else:
        normalized = _resample_shape(inflow_shape, sample_count)
        inflow = (
            normalized
            * cardiac_output_l_min
            / 60.0
            / 1000.0
        )
    q_hat = np.fft.rfft(inflow)
    max_harmonic = min(harmonic_count, q_hat.size - 1)
    q_hat[max_harmonic + 1:] = 0.0
    frequencies = np.fft.rfftfreq(
        sample_count,
        d=period_s / sample_count,
    )

    pressure_hat_by_branch = {
        branch_id: np.zeros_like(q_hat, dtype=np.complex128)
        for branch_id in branch_by_id
    }
    flow_hat_by_branch = {
        branch_id: np.zeros_like(q_hat, dtype=np.complex128)
        for branch_id in branch_by_id
    }
    outlet_pressure_hat = {
        node_id: np.zeros_like(q_hat, dtype=np.complex128)
        for node_id in outlets
    }
    root_pressure_hat = np.zeros_like(q_hat, dtype=np.complex128)

    for harmonic in range(max_harmonic + 1):
        omega = 2.0 * math.pi * frequencies[harmonic]
        impedance_cache: dict[int, complex] = {}
        transfer_cache: dict[int, tuple[complex, complex, float]] = {}

        def terminal_impedance(node_id: int) -> complex:
            outlet = outlets[node_id]
            resistance = float(outlet["resistance_pa_s_m3"])
            compliance = float(outlet["compliance_m3_pa"])
            if harmonic == 0:
                return complex(resistance, 0.0)
            return resistance / (1.0 + 1j * omega * resistance * compliance)

        def branch_input_impedance(branch_id: int) -> complex:
            if branch_id in impedance_cache:
                return impedance_cache[branch_id]
            branch = branch_by_id[branch_id]
            end_node = int(branch["end_node"])
            child_ids = children_by_node.get(end_node, [])
            distal_load = (
                _parallel([branch_input_impedance(child) for child in child_ids])
                if child_ids
                else terminal_impedance(end_node)
            )
            length = float(branch["length_m"])
            resistance_per_m = float(branch["resistance_per_m"])
            if harmonic == 0:
                value = distal_load + resistance_per_m * length
                transfer_cache[branch_id] = (
                    complex(1.0, 0.0),
                    complex(resistance_per_m * length, 0.0),
                    0.0,
                )
            else:
                series = resistance_per_m + 1j * omega * float(branch["inertance_per_m"])
                shunt = 1j * omega * float(branch["compliance_per_m"])
                gamma = np.sqrt(series * shunt)
                characteristic = np.sqrt(series / shunt)
                tanh_value = np.tanh(gamma * length)
                value = characteristic * (
                    distal_load + characteristic * tanh_value
                ) / (
                    characteristic + distal_load * tanh_value
                )
                transfer_cache[branch_id] = (
                    np.cosh(gamma * length),
                    characteristic * np.sinh(gamma * length),
                    float(abs(gamma)),
                )
            impedance_cache[branch_id] = complex(value)
            return complex(value)

        root_impedance = _parallel([
            branch_input_impedance(branch_id)
            for branch_id in root_branches
        ])
        root_pressure = root_impedance * q_hat[harmonic]
        root_pressure_hat[harmonic] = root_pressure

        def propagate(node_id: int, node_pressure: complex) -> None:
            child_ids = children_by_node.get(node_id, [])
            for branch_id in child_ids:
                branch = branch_by_id[branch_id]
                input_impedance = branch_input_impedance(branch_id)
                input_flow = node_pressure / input_impedance
                pressure_hat_by_branch[branch_id][harmonic] = node_pressure
                flow_hat_by_branch[branch_id][harmonic] = input_flow
                end_node = int(branch["end_node"])
                if harmonic == 0:
                    distal_pressure = (
                        node_pressure
                        - float(branch["resistance_per_m"])
                        * float(branch["length_m"])
                        * input_flow
                    )
                else:
                    cosh_value, z_sinh, _ = transfer_cache[branch_id]
                    series = (
                        float(branch["resistance_per_m"])
                        + 1j * omega * float(branch["inertance_per_m"])
                    )
                    shunt = 1j * omega * float(branch["compliance_per_m"])
                    characteristic = np.sqrt(series / shunt)
                    sinh_over_z = z_sinh / (characteristic**2)
                    distal_pressure = (
                        cosh_value * node_pressure
                        - z_sinh * input_flow
                    )
                    _ = -sinh_over_z * node_pressure + cosh_value * input_flow
                if end_node in outlets:
                    outlet_pressure_hat[end_node][harmonic] = distal_pressure
                propagate(end_node, distal_pressure)

        propagate(root_node, root_pressure)

    phase = np.arange(sample_count, dtype=np.float64) / sample_count
    time_s = phase * period_s
    root_pressure_mmhg = (
        np.fft.irfft(root_pressure_hat, n=sample_count)
        * PA_TO_MMHG
    ) + venous_pressure_mmhg
    root_flow_l_min = inflow * 60.0 * 1000.0
    terminal_results: dict[str, Any] = {}
    for node_id, spectrum in outlet_pressure_hat.items():
        pressure = (
            np.fft.irfft(spectrum, n=sample_count) * PA_TO_MMHG
            + venous_pressure_mmhg
        )
        outlet = outlets[node_id]
        terminal_results[str(node_id)] = {
            **outlet,
            "resistance_pa_s_m3": round(
                float(outlet["resistance_pa_s_m3"]),
                3,
            ),
            "compliance_m3_pa": float(outlet["compliance_m3_pa"]),
            "predicted_sbp_mmhg": round(float(pressure.max()), 3),
            "predicted_dbp_mmhg": round(float(pressure.min()), 3),
            "predicted_map_mmhg": round(float(pressure.mean()), 3),
            "pressure_mmhg": [round(float(value), 4) for value in pressure],
        }

    branch_results: dict[str, Any] = {}
    for branch_id, branch in branch_by_id.items():
        pressure = (
            np.fft.irfft(
                pressure_hat_by_branch[branch_id],
                n=sample_count,
            )
            * PA_TO_MMHG
        ) + venous_pressure_mmhg
        flow = (
            np.fft.irfft(
                flow_hat_by_branch[branch_id],
                n=sample_count,
            )
            * 60.0
            * 1000.0
        )
        branch_results[str(branch_id)] = {
            "start_node": int(branch["start_node"]),
            "end_node": int(branch["end_node"]),
            "length_mm": round(float(branch["length_m"]) * 1000.0, 4),
            "mean_radius_mm": round(float(branch["radius_m"]) * 1000.0, 4),
            "wave_speed_m_s": round(float(branch["wave_speed_m_s"]), 4),
            "pressure_in_mmhg": [round(float(value), 4) for value in pressure],
            "flow_in_l_min": [round(float(value), 5) for value in flow],
        }

    cuff_targets = _terminal_targets(physiology)
    group_errors = []
    for result in terminal_results.values():
        group = str(result["terminal_group"])
        target = cuff_targets.get(group)
        if target is not None:
            group_errors.append(
                abs(float(result["predicted_map_mmhg"]) - target)
            )
    result = {
        "solver": "linearized-1d-frequency-domain-v1",
        "model_scope": "research_prototype_requires_validation",
        "governing_model": {
            "continuity": "dA/dt + dQ/dx = 0",
            "momentum": "dQ/dt + A/rho*dP/dx + viscous_loss = 0 (linearized)",
            "wall": "linear elastic thin-wall tube law",
            "junctions": "continuous pressure and conserved flow",
            "outlets": "resistance-compliance Windkessel",
        },
        "inputs": {
            "heart_rate_bpm": heart_rate,
            "cardiac_output_l_min": round(cardiac_output_l_min, 4),
            "sample_count": sample_count,
            "harmonic_count": max_harmonic,
            "blood_density_kg_m3": blood_density_kg_m3,
            "blood_viscosity_pa_s": blood_viscosity_pa_s,
            "young_modulus_pa": young_modulus_pa,
        },
        "summary": {
            "estimated_cbsp_mmhg": round(float(root_pressure_mmhg.max()), 3),
            "central_dbp_mmhg": round(float(root_pressure_mmhg.min()), 3),
            "central_map_mmhg": round(float(root_pressure_mmhg.mean()), 3),
            "cardiac_output_l_min": round(float(root_flow_l_min.mean()), 4),
            "mean_terminal_map_error_mmhg": round(
                float(sum(group_errors) / max(len(group_errors), 1)),
                4,
            ),
            "branch_count": len(branches),
            "terminal_count": len(outlets),
        },
        "waveform": [
            {
                "phase": round(float(phase[index]), 5),
                "time_s": round(float(time_s[index]), 5),
                "pressure_mmhg": round(float(root_pressure_mmhg[index]), 4),
                "flow_l_min": round(float(root_flow_l_min[index]), 5),
            }
            for index in range(sample_count)
        ],
        "terminals": terminal_results,
        "branches": branch_results,
        "warnings": [
            "This is a linearized research solver, not a clinically validated model.",
            "Automatic centerline topology and terminal labels require manual review.",
            "ECG determines timing only; it does not directly measure aortic flow.",
            "Cardiac output remains an estimate unless an independent flow measurement is supplied.",
        ],
    }
    return result


def solve_from_files(
    network_path: str | Path,
    physiology: dict[str, float],
    output_path: str | Path,
    *,
    inflow_shape: list[float] | None = None,
    cardiac_output_l_min: float | None = None,
    **options: Any,
) -> dict[str, Any]:
    network = json.loads(Path(network_path).read_text(encoding="utf-8"))
    result = solve_linear_1d(
        network,
        physiology,
        inflow_shape=inflow_shape,
        cardiac_output_l_min=cardiac_output_l_min,
        **options,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result
