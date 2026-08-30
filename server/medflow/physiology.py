"""Patient CSV normalization and ECG-derived heart-rate extraction."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any


FIELD_ALIASES = {
    "case_id": (
        "case_id", "case", "病例", "病例号", "编号", "id", "patient_id",
    ),
    "height_cm": (
        "height_cm", "height", "身高", "身高cm", "身高(cm)",
    ),
    "weight_kg": (
        "weight_kg", "weight", "体重", "体重kg", "体重(kg)",
    ),
    "left_arm_sbp": (
        "left_arm_sbp", "左臂收缩压", "左上肢收缩压", "左臂sbp", "左上肢sbp",
    ),
    "left_arm_dbp": (
        "left_arm_dbp", "左臂舒张压", "左上肢舒张压", "左臂dbp", "左上肢dbp",
    ),
    "right_arm_sbp": (
        "right_arm_sbp", "右臂收缩压", "右上肢收缩压", "右臂sbp", "右上肢sbp",
    ),
    "right_arm_dbp": (
        "right_arm_dbp", "右臂舒张压", "右上肢舒张压", "右臂dbp", "右上肢dbp",
    ),
    "left_ankle_sbp": (
        "left_ankle_sbp", "左踝收缩压", "左下肢收缩压", "左踝sbp", "左下肢sbp",
    ),
    "left_ankle_dbp": (
        "left_ankle_dbp", "左踝舒张压", "左下肢舒张压", "左踝dbp", "左下肢dbp",
    ),
    "right_ankle_sbp": (
        "right_ankle_sbp", "右踝收缩压", "右下肢收缩压", "右踝sbp", "右下肢sbp",
    ),
    "right_ankle_dbp": (
        "right_ankle_dbp", "右踝舒张压", "右下肢舒张压", "右踝dbp", "右下肢dbp",
    ),
    "heart_rate": (
        "heart_rate", "hr", "心率", "心率bpm", "心率(bpm)",
    ),
}


def _normalize_header(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", value.strip().lower())


NORMALIZED_ALIASES = {
    canonical: {_normalize_header(alias) for alias in aliases}
    for canonical, aliases in FIELD_ALIASES.items()
}


def _cell_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _matrix_to_dict_rows(matrix: list[list[Any]]) -> list[dict[str, str]]:
    cleaned = [
        [_cell_to_text(value) for value in row]
        for row in matrix
        if any(_cell_to_text(value) for value in row)
    ]
    if not cleaned:
        return []

    all_aliases = set().union(*NORMALIZED_ALIASES.values())
    header_index = 0
    best_score = -1
    for index, row in enumerate(cleaned[:20]):
        normalized = {_normalize_header(value) for value in row if value}
        score = len(normalized & all_aliases)
        if score > best_score:
            header_index = index
            best_score = score
    if best_score <= 0:
        header_index = 0

    raw_headers = cleaned[header_index]
    headers: list[str] = []
    seen: dict[str, int] = {}
    for column_index, value in enumerate(raw_headers):
        base = value or f"column_{column_index + 1}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        headers.append(base if count == 0 else f"{base}_{count + 1}")

    result: list[dict[str, str]] = []
    for row in cleaned[header_index + 1:]:
        values = row + [""] * max(0, len(headers) - len(row))
        record = {headers[index]: values[index] for index in range(len(headers))}
        if any(value.strip() for value in record.values()):
            result.append(record)
    return result


def _decode_text_table(raw: bytes, path: Path) -> str:
    last_error: Exception | None = None
    for encoding in (
        "utf-8-sig", "utf-8", "gb18030", "gbk",
        "utf-16", "utf-16-le", "utf-16-be",
    ):
        try:
            text = raw.decode(encoding)
            if "\x00" in text and encoding not in {"utf-16", "utf-16-le", "utf-16-be"}:
                continue
            return text
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(
        f"unable to decode patient table as text: {path}; "
        "supported formats are CSV/XLS/XLSX"
    ) from last_error


def _read_text_table(raw: bytes, path: Path) -> list[dict[str, str]]:
    import io

    text = _decode_text_table(raw, path)
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = dialect.delimiter
    except csv.Error:
        delimiter = ","
    matrix = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    return _matrix_to_dict_rows(matrix)


def _read_xlsx_table(raw: bytes, path: Path) -> list[dict[str, str]]:
    import io

    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("openpyxl is required to read XLSX patient tables") from exc
    try:
        workbook = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    except Exception as exc:
        raise ValueError(f"unable to read XLSX patient table: {path}") from exc
    try:
        worksheet = workbook.active
        matrix = [list(row) for row in worksheet.iter_rows(values_only=True)]
    finally:
        workbook.close()
    return _matrix_to_dict_rows(matrix)


def _read_xls_table(raw: bytes, path: Path) -> list[dict[str, str]]:
    try:
        import xlrd
    except ImportError as exc:
        raise RuntimeError("xlrd is required to read XLS patient tables") from exc
    try:
        workbook = xlrd.open_workbook(file_contents=raw)
        worksheet = workbook.sheet_by_index(0)
        matrix = [worksheet.row_values(index) for index in range(worksheet.nrows)]
    except Exception as exc:
        raise ValueError(f"unable to read XLS patient table: {path}") from exc
    return _matrix_to_dict_rows(matrix)


def _detect_patient_table_format(raw: bytes) -> str:
    import io
    import zipfile

    if raw.startswith(b"\xD0\xCF\x11\xE0\xA1\xB1\x1A\xE1"):
        return "xls"
    if raw.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                names = set(archive.namelist())
            if "xl/workbook.xml" in names:
                return "xlsx"
        except zipfile.BadZipFile:
            pass
        return "unsupported_zip"
    return "csv"


def _read_patient_table_rows(path: Path) -> tuple[list[dict[str, str]], str]:
    raw = path.read_bytes()
    if not raw:
        raise ValueError("patient table is empty")
    table_format = _detect_patient_table_format(raw)
    if table_format == "xlsx":
        return _read_xlsx_table(raw, path), table_format
    if table_format == "xls":
        return _read_xls_table(raw, path), table_format
    if table_format == "unsupported_zip":
        raise ValueError(
            f"unsupported ZIP-based patient table: {path}; "
            "please upload CSV, XLS or XLSX"
        )
    return _read_text_table(raw, path), table_format

def load_patient_table(
    path: str | Path,
    *,
    case_id: str | None = None,
) -> dict[str, float | str]:
    path = Path(path)
    rows, table_format = _read_patient_table_rows(path)
    if not rows:
        raise ValueError("patient table is empty")
    headers = {
        _normalize_header(header): header
        for header in rows[0]
        if header is not None
    }
    mapping: dict[str, str] = {}
    for canonical, aliases in NORMALIZED_ALIASES.items():
        match = next((headers[item] for item in aliases if item in headers), None)
        if match is not None:
            mapping[canonical] = match
    required = {
        "height_cm", "weight_kg",
        "left_arm_sbp", "left_arm_dbp",
        "right_arm_sbp", "right_arm_dbp",
        "left_ankle_sbp", "left_ankle_dbp",
        "right_ankle_sbp", "right_ankle_dbp",
    }
    missing = sorted(required - mapping.keys())
    if missing:
        raise ValueError(
            f"patient {table_format.upper()} table is missing required columns: " + ", ".join(missing)
        )
    selected = rows[0]
    if case_id is not None:
        if "case_id" not in mapping:
            if len(rows) != 1:
                raise ValueError("patient table has multiple rows but no recognizable case column")
        else:
            selected = next(
                (
                    row for row in rows
                    if str(row.get(mapping["case_id"], "")).strip() == str(case_id)
                ),
                None,
            )
            if selected is None:
                raise ValueError(f"case {case_id} was not found in patient table")
    output: dict[str, float | str] = {}
    for canonical, column in mapping.items():
        raw = str(selected.get(column, "")).strip()
        if not raw:
            continue
        if canonical == "case_id":
            output[canonical] = raw
        else:
            try:
                output[canonical] = float(raw)
            except ValueError as exc:
                raise ValueError(
                    f"column {column} contains a non-numeric value: {raw}"
                ) from exc
    return output



def load_patient_csv(
    path: str | Path,
    *,
    case_id: str | None = None,
) -> dict[str, float | str]:
    """Backward-compatible alias for CSV/XLS/XLSX patient-table loading."""
    return load_patient_table(path, case_id=case_id)

def _detect_r_peaks(signal: Any, sampling_frequency_hz: float) -> dict[str, Any]:
    import numpy as np
    from scipy import signal as scipy_signal

    values = np.asarray(signal, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < max(100, int(sampling_frequency_hz * 2)):
        raise ValueError("ECG signal is too short")
    values = scipy_signal.detrend(values)
    nyquist = sampling_frequency_hz / 2.0
    high = min(20.0 / nyquist, 0.95)
    low = min(5.0 / nyquist, high * 0.5)
    b, a = scipy_signal.butter(2, [low, high], btype="bandpass")
    filtered = scipy_signal.filtfilt(b, a, values)
    energy = np.square(np.gradient(filtered))
    window = max(1, int(round(0.08 * sampling_frequency_hz)))
    integrated = np.convolve(
        energy,
        np.ones(window, dtype=np.float64) / window,
        mode="same",
    )
    distance = max(1, int(round(0.30 * sampling_frequency_hz)))
    prominence = max(float(np.std(integrated)) * 0.7, 1e-12)
    peaks, _ = scipy_signal.find_peaks(
        integrated,
        distance=distance,
        prominence=prominence,
    )
    if peaks.size < 2:
        raise ValueError("fewer than two R peaks were detected")
    rr = np.diff(peaks) / sampling_frequency_hz
    rr = rr[(rr >= 0.30) & (rr <= 2.0)]
    if rr.size == 0:
        raise ValueError("detected RR intervals are outside physiological limits")
    median_rr = float(np.median(rr))
    heart_rate = 60.0 / median_rr
    return {
        "heart_rate": round(heart_rate, 4),
        "median_rr_s": round(median_rr, 6),
        "r_peak_count": int(peaks.size),
        "r_peak_times_s": [
            round(float(index / sampling_frequency_hz), 6)
            for index in peaks
        ],
        "sampling_frequency_hz": float(sampling_frequency_hz),
    }


def _load_ecg_csv(path: Path) -> tuple[Any, float]:
    import numpy as np

    rows = _read_text_table(path.read_bytes(), path)
    if not rows:
        raise ValueError("ECG CSV is empty")
    headers = list(rows[0])
    normalized = {_normalize_header(header): header for header in headers}
    time_header = next(
        (
            normalized[key] for key in ("times", "time", "时间s", "时间")
            if key in normalized
        ),
        None,
    )
    signal_header = next(
        (
            normalized[key] for key in ("ecg", "signal", "value", "电压", "波形")
            if key in normalized
        ),
        None,
    )
    if signal_header is None:
        numeric_candidates = [
            header for header in headers
            if header != time_header
        ]
        if not numeric_candidates:
            raise ValueError("ECG CSV has no signal column")
        signal_header = numeric_candidates[0]
    values = np.asarray(
        [float(row[signal_header]) for row in rows],
        dtype=np.float64,
    )
    if time_header:
        times = np.asarray(
            [float(row[time_header]) for row in rows],
            dtype=np.float64,
        )
        differences = np.diff(times)
        sampling_frequency = 1.0 / float(np.median(differences[differences > 0]))
    else:
        raise ValueError("ECG CSV needs a time column to determine sampling rate")
    return values, sampling_frequency


def _load_dicom_waveform(path: Path) -> tuple[Any, float, str]:
    import numpy as np
    import pydicom

    dataset = pydicom.dcmread(str(path), force=True)
    sequences = getattr(dataset, "WaveformSequence", None)
    if not sequences:
        raise ValueError("DICOM file does not contain WaveformSequence")
    candidates = []
    for index, item in enumerate(sequences):
        sampling_frequency = float(item.SamplingFrequency)
        try:
            from pydicom.waveforms import multiplex_array

            data = multiplex_array(dataset, index, as_raw=False)
        except Exception:
            channels = int(item.NumberOfWaveformChannels)
            samples = int(item.NumberOfWaveformSamples)
            interpretation = str(item.WaveformSampleInterpretation)
            dtype = {
                "SS": "<i2", "US": "<u2", "SL": "<i4", "UL": "<u4",
            }.get(interpretation)
            if dtype is None:
                raise ValueError(
                    f"unsupported waveform interpretation: {interpretation}"
                )
            data = np.frombuffer(item.WaveformData, dtype=dtype).reshape(
                samples,
                channels,
            )
        if data.ndim == 1:
            data = data[:, None]
        for channel in range(data.shape[1]):
            values = np.asarray(data[:, channel], dtype=np.float64)
            scale = float(np.percentile(values, 99) - np.percentile(values, 1))
            spread = max(float(np.std(values)), 1e-12)
            candidates.append((
                scale / spread,
                values,
                sampling_frequency,
                f"multiplex_{index}_channel_{channel}",
            ))
    if not candidates:
        raise ValueError("DICOM waveform contains no channels")
    _, values, sampling_frequency, channel_name = max(
        candidates,
        key=lambda item: item[0],
    )
    return values, sampling_frequency, channel_name


def load_ecg_heart_rate(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        values, sampling_frequency = _load_ecg_csv(path)
        channel = "csv_signal"
        source = "csv"
    else:
        values, sampling_frequency, channel = _load_dicom_waveform(path)
        source = "dicom_waveform"
    result = _detect_r_peaks(values, sampling_frequency)
    result.update({
        "source": source,
        "channel": channel,
        "file_name": path.name,
    })
    return result


def load_case_physiology(
    patient_csv_path: str | Path,
    ecg_path: str | Path,
    *,
    case_id: str,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    physiology = load_patient_table(patient_csv_path, case_id=case_id)
    ecg = load_ecg_heart_rate(ecg_path)
    physiology["heart_rate"] = float(ecg["heart_rate"])
    result = {
        "case_id": case_id,
        "physiology": physiology,
        "ecg": ecg,
        "interpretation": (
            "ECG supplies RR timing and heart rate only; it is not treated as "
            "a measured aortic flow waveform."
        ),
    }
    if report_path is not None:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return result
