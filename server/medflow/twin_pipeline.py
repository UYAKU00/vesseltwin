"""Materialize, validate and execute the patient-specific twin pipeline."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Callable

from .centerline import extract_centerline
from .config import Settings
from .physiology import load_case_physiology
from .solver_1d import solve_from_files
from .storage import download_object, upload_object


EXPECTED_OOKI_FILES = {
    "aorta.nii.gz",
    "brachiocephalic_trunk.nii.gz",
    "brachiocephalic_vein_left.nii.gz",
    "brachiocephalic_vein_right.nii.gz",
    "common_carotid_artery_left.nii.gz",
    "common_carotid_artery_right.nii.gz",
    "iliac_artery_left.nii.gz",
    "iliac_artery_right.nii.gz",
    "iliac_vena_left.nii.gz",
    "iliac_vena_right.nii.gz",
    "inferior_vena_cava.nii.gz",
    "portal_vein_and_splenic_vein.nii.gz",
    "pulmonary_vein.nii.gz",
    "subclavian_artery_left.nii.gz",
    "subclavian_artery_right.nii.gz",
    "superior_vena_cava.nii.gz",
}

Progress = Callable[[int, str], None]


def _safe_extract_zip(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    target_root = target.resolve()
    with zipfile.ZipFile(archive) as stream:
        members = stream.infolist()
        if len(members) > 250_000:
            raise ValueError("archive contains too many files")
        if sum(item.file_size for item in members) > 200 * 1024**3:
            raise ValueError("archive expands beyond the 200 GiB job limit")
        for item in members:
            destination = (target / item.filename).resolve()
            if destination != target_root and target_root not in destination.parents:
                raise ValueError(f"archive contains an unsafe path: {item.filename}")
            mode = item.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"archive contains a symbolic link: {item.filename}")
            if item.file_size > 30 * 1024**3:
                raise ValueError(f"archive member is too large: {item.filename}")
        stream.extractall(target)


def _files_named(root: Path, names: set[str]) -> dict[str, Path]:
    output: dict[str, Path] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.name.lower() in names:
            output.setdefault(path.name.lower(), path)
    return output


def _prepare_seg_tree(extracted: Path, normalized: Path, case_id: str) -> Path:
    expected = {
        f"{case_id.lower()}.nii",
        f"{case_id.lower()}.nii.gz",
        f"{case_id.lower()}_xiaotui.nii",
        f"{case_id.lower()}_xiaotui.nii.gz",
    }
    found = _files_named(extracted, expected)
    whole = found.get(f"{case_id.lower()}.nii") or found.get(f"{case_id.lower()}.nii.gz")
    lower = found.get(f"{case_id.lower()}_xiaotui.nii") or found.get(f"{case_id.lower()}_xiaotui.nii.gz")
    if not whole or not lower:
        raise ValueError(
            "seg archive must contain both case/case.nii(.gz) and "
            "case/case_xiaotui.nii(.gz)"
        )
    case_dir = normalized / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(whole, case_dir / whole.name)
    shutil.copy2(lower, case_dir / lower.name)
    return normalized


def _prepare_ooki_tree(extracted: Path, normalized: Path, case_id: str) -> Path:
    found = _files_named(extracted, EXPECTED_OOKI_FILES)
    missing = sorted(EXPECTED_OOKI_FILES - found.keys())
    if missing:
        raise ValueError("ooki archive is missing required masks: " + ", ".join(missing))
    case_dir = normalized / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(EXPECTED_OOKI_FILES):
        shutil.copy2(found[name], case_dir / name)
    return normalized


def _prepare_dicom_tree(extracted: Path, normalized: Path, case_id: str) -> Path:
    named = [path for path in extracted.rglob(case_id) if path.is_dir()]
    source = named[0] if named else extracted
    dicom_files = [path for path in source.rglob("*") if path.is_file()]
    if not dicom_files:
        raise ValueError("DICOM archive contains no files")
    case_dir = normalized / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    for index, source_file in enumerate(dicom_files):
        relative = source_file.relative_to(source)
        destination = case_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination = destination.with_name(f"{index}_{destination.name}")
        shutil.copy2(source_file, destination)
    return normalized


def _normalize_binary_mask(source: Path, target: Path) -> dict[str, Any]:
    import numpy as np
    import SimpleITK as sitk

    image = sitk.ReadImage(str(source))
    if image.GetDimension() != 3:
        raise ValueError("mask must be a 3D NIfTI image")
    array = sitk.GetArrayFromImage(image)
    finite = np.isfinite(array)
    if not bool(np.all(finite)):
        raise ValueError("mask contains NaN or infinite values")
    binary = array > 0
    voxels = int(np.count_nonzero(binary))
    if voxels == 0:
        raise ValueError("mask is empty")
    output = sitk.GetImageFromArray(binary.astype(np.uint8))
    output.CopyInformation(image)
    target.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(output, str(target), True)
    return {
        "voxel_count": voxels,
        "size_xyz": list(image.GetSize()),
        "spacing_xyz_mm": [round(float(value), 6) for value in image.GetSpacing()],
    }


def _run_user_segmentation(
    settings: Settings,
    definition: dict[str, Any],
    inputs_dir: Path,
    output_dir: Path,
) -> Path:
    case_id = str(definition["case_id"])
    archive_specs = {
        "dicom": definition["dicom_archive_key"],
        "seg": definition["seg_archive_key"],
        "ooki": definition["ooki_archive_key"],
    }
    extracted: dict[str, Path] = {}
    for name, object_key in archive_specs.items():
        archive = download_object(settings, object_key, inputs_dir / f"{name}.zip")
        extracted[name] = inputs_dir / f"{name}_extracted"
        _safe_extract_zip(archive, extracted[name])
    dicom_root = _prepare_dicom_tree(extracted["dicom"], inputs_dir / "dicom", case_id)
    seg_root = _prepare_seg_tree(extracted["seg"], inputs_dir / "seg", case_id)
    ooki_root = _prepare_ooki_tree(extracted["ooki"], inputs_dir / "ooki", case_id)
    segmentation_dir = output_dir / "segmentation"
    env = os.environ.copy()
    env.update({
        "VESSELTWIN_DICOM_ROOT": str(dicom_root),
        "VESSELTWIN_CASE_NAMES": case_id,
        "VESSELTWIN_SEG_DIR": str(seg_root),
        "VESSELTWIN_OOKI_DIR": str(ooki_root),
        "VESSELTWIN_SEGMENTATION_OUTPUT_DIR": str(segmentation_dir),
        "VESSELTWIN_OVERWRITE": "true",
        "VESSELTWIN_MINIMAL_OUTPUTS": "true",
        "VESSELTWIN_GPU_DEVICE_ID": "0",
    })
    completed = subprocess.run(
        [sys.executable, "-m", "vendor.cta_frangi.main"],
        env=env,
        cwd=str(Path(settings.project_root) / "server"),
        capture_output=True,
        text=True,
        timeout=settings.segmentation_timeout_seconds,
        check=False,
    )
    (output_dir / "segmentation_stdout.log").write_text(completed.stdout, encoding="utf-8")
    (output_dir / "segmentation_stderr.log").write_text(completed.stderr, encoding="utf-8")
    if completed.returncode != 0:
        tail = completed.stderr[-3000:] or completed.stdout[-3000:]
        raise RuntimeError(f"user segmentation code failed (exit {completed.returncode}): {tail}")
    result = segmentation_dir / f"{case_id}_complete_artery_small_vessels_no_large_veins_final.nii.gz"
    if not result.exists():
        raise RuntimeError("segmentation completed without the expected final mask")
    return result


def run_twin_pipeline(
    settings: Settings,
    task_id: str,
    owner: str,
    definition: dict[str, Any],
    progress: Progress,
) -> dict[str, Any]:
    case_id = str(definition["case_id"])
    job_dir = Path(settings.job_data_root) / task_id
    inputs_dir = job_dir / "inputs"
    output_dir = job_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    progress(5, "Preparing input files")

    raw_mask = output_dir / "initial_mask_raw.nii.gz"
    if definition["input_mode"] == "existing_mask":
        download_object(settings, definition["mask_object_key"], raw_mask)
    else:
        progress(10, "Validating DICOM, TotalSegmentator and OOKI packages")
        raw_mask = _run_user_segmentation(settings, definition, inputs_dir, output_dir)
    mask_path = output_dir / "initial_mask.nii.gz"
    mask_quality = _normalize_binary_mask(raw_mask, mask_path)
    progress(46, "Initial binary vessel mask is ready")

    patient_csv = download_object(settings, definition["patient_csv_key"], inputs_dir / "patient.csv")
    ecg_suffix = Path(definition["ecg_object_key"]).suffix or ".dcm"
    ecg_path = download_object(settings, definition["ecg_object_key"], inputs_dir / f"ecg{ecg_suffix}")
    physiology_report = load_case_physiology(
        patient_csv,
        ecg_path,
        case_id=case_id,
        report_path=output_dir / "physiology.json",
    )
    progress(56, "Patient CSV/XLS/XLSX table and ECG timing were parsed")

    centerline_dir = output_dir / "centerline"
    network = extract_centerline(
        mask_path,
        centerline_dir,
        minimum_branch_length_mm=float(definition.get("minimum_branch_length_mm", 4.0)),
    )
    progress(78, "Centerline, radii and rooted topology were extracted")

    solver_result = solve_from_files(
        centerline_dir / "centerline_network.json",
        physiology_report["physiology"],
        output_dir / "simulation_1d.json",
        cardiac_output_l_min=definition.get("cardiac_output_l_min"),
    )
    progress(92, "Linearized 1D arterial-network solver completed")

    manifest = {
        "task_id": task_id,
        "case_id": case_id,
        "input_mode": definition["input_mode"],
        "mask_quality": mask_quality,
        "centerline_quality": network["quality"],
        "simulation_summary": solver_result["summary"],
        "warnings": list(dict.fromkeys(network["warnings"] + solver_result["warnings"])),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    prefix = f"results/{owner}/{case_id}/{task_id}"
    artifacts: dict[str, str] = {}
    for source in sorted(output_dir.rglob("*")):
        if source.is_file():
            relative = source.relative_to(output_dir).as_posix()
            key = f"{prefix}/{relative}"
            upload_object(settings, source, key)
            artifacts[relative] = key
    progress(99, "Result artifacts were saved to local storage")
    return {**manifest, "artifacts": artifacts}
