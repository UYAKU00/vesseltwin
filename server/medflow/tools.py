from __future__ import annotations

from typing import Any


TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "dicom_to_nifti": {
        "title": "DICOM 转 NIfTI",
        "allowed_parameters": {"input_object_key", "case_id", "output_name"},
    },
    "vessel_segmentation": {
        "title": "CTA 血管分割",
        "allowed_parameters": {"input", "model", "threshold", "gpu_id"},
    },
    "rigid_registration": {
        "title": "刚性配准",
        "allowed_parameters": {"fixed", "moving", "metric", "sampling"},
    },
    "remove_small_components": {
        "title": "移除小连通域",
        "allowed_parameters": {"input", "min_voxels", "connectivity"},
    },
    "export_stl": {
        "title": "导出 STL",
        "allowed_parameters": {"input", "output_name", "smoothing_iterations"},
    },
    "extract_centerline": {
        "title": "提取中心线与分支拓扑",
        "allowed_parameters": {"input_mask", "minimum_branch_length_mm", "smoothing"},
    },
    "build_1d_network": {
        "title": "建立 1D 弹性血管网络",
        "allowed_parameters": {"centerline", "wall_model", "blood_density", "blood_viscosity"},
    },
    "fit_windkessel": {
        "title": "拟合 Windkessel 边界",
        "allowed_parameters": {"network", "physiology", "outlet_groups", "max_iterations"},
    },
    "run_hemodynamics": {
        "title": "运行患者特异性血流仿真",
        "allowed_parameters": {"network", "boundary_conditions", "cycles", "time_step"},
    },
    "generate_twin_report": {
        "title": "生成数字孪生实验报告",
        "allowed_parameters": {"simulation", "include_waveforms", "include_parameters"},
    },
}


def validate_definition(definition: dict[str, Any]) -> dict[str, Any]:
    steps = definition.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("workflow must contain at least one step")
    seen: set[str] = set()
    for step in steps:
        step_id = str(step.get("id", ""))
        tool = step.get("tool")
        if not step_id or step_id in seen:
            raise ValueError("step ids must be non-empty and unique")
        if tool not in TOOL_REGISTRY:
            raise ValueError(f"tool is not allowlisted: {tool}")
        parameters = step.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError(f"parameters for {step_id} must be an object")
        unknown = set(parameters) - TOOL_REGISTRY[tool]["allowed_parameters"]
        if unknown:
            raise ValueError(f"unsupported parameters for {tool}: {sorted(unknown)}")
        dependencies = step.get("depends_on", [])
        if any(dependency not in seen for dependency in dependencies):
            raise ValueError(f"step {step_id} has an unknown or forward dependency")
        seen.add(step_id)
    return definition


def execute_tool(tool: str, parameters: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Safe adapter boundary. Replace each branch with the real imaging function."""
    if tool not in TOOL_REGISTRY:
        raise ValueError(f"unknown tool: {tool}")
    case_id = context.get("case_id", "unknown")
    outputs = context.setdefault("outputs", {})
    if tool == "dicom_to_nifti":
        result = {"object_key": f"results/{case_id}/{case_id}_image.nii.gz", "format": "nifti"}
    elif tool == "vessel_segmentation":
        result = {"object_key": f"results/{case_id}/{case_id}_vessel_mask.nii.gz", "voxel_count": 1_015_938}
    elif tool == "rigid_registration":
        result = {"object_key": f"results/{case_id}/{case_id}_registered.nii.gz", "metric_after": 0.2539}
    elif tool == "remove_small_components":
        result = {"object_key": f"results/{case_id}/{case_id}_cleaned.nii.gz", "removed_components": 173}
    elif tool == "export_stl":
        result = {"object_key": f"results/{case_id}/{case_id}_vessels.stl", "format": "stl"}
    elif tool == "extract_centerline":
        result = {"object_key": f"results/{case_id}/{case_id}_centerline.vtp", "segments": 42, "outlets": 18}
    elif tool == "build_1d_network":
        result = {"object_key": f"results/{case_id}/{case_id}_network.json", "segments": 42, "wall_model": "elastic"}
    elif tool == "fit_windkessel":
        result = {"object_key": f"results/{case_id}/{case_id}_windkessel.json", "outlets": 18, "fit_status": "engineering_demo"}
    elif tool == "run_hemodynamics":
        result = {"object_key": f"results/{case_id}/{case_id}_simulation.json", "cycles": parameters.get("cycles", 8), "solver": "adapter_required"}
    elif tool == "generate_twin_report":
        result = {"object_key": f"results/{case_id}/{case_id}_report.pdf", "scope": "research_only"}
    else:
        raise ValueError(f"tool adapter is not implemented: {tool}")
    outputs[tool] = result
    return result
