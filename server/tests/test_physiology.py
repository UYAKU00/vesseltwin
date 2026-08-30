import csv
import math

from medflow.physiology import load_case_physiology


def test_patient_csv_and_ecg_are_normalized(tmp_path):
    patient_path = tmp_path / "patients.csv"
    with patient_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "病例号", "身高(cm)", "体重(kg)",
            "左臂收缩压", "左臂舒张压", "右臂收缩压", "右臂舒张压",
            "左踝收缩压", "左踝舒张压", "右踝收缩压", "右踝舒张压",
        ])
        writer.writerow(["1002", 168, 62, 118, 72, 121, 74, 132, 75, 130, 76])

    ecg_path = tmp_path / "ecg.csv"
    sampling_frequency = 250
    with ecg_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "ecg"])
        for index in range(sampling_frequency * 10):
            time_s = index / sampling_frequency
            baseline = 0.03 * math.sin(2 * math.pi * 1.3 * time_s)
            peak = math.exp(-((time_s % 1.0) - 0.12) ** 2 / 0.00012)
            writer.writerow([time_s, baseline + peak])

    result = load_case_physiology(patient_path, ecg_path, case_id="1002")
    assert result["physiology"]["height_cm"] == 168
    assert result["physiology"]["right_ankle_dbp"] == 76
    assert 58 <= result["physiology"]["heart_rate"] <= 62
    assert result["ecg"]["r_peak_count"] >= 8


def _write_patient_xlsx(path):
    from openpyxl import Workbook

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append([
        "病例号", "身高(cm)", "体重(kg)",
        "左臂收缩压", "左臂舒张压", "右臂收缩压", "右臂舒张压",
        "左踝收缩压", "左踝舒张压", "右踝收缩压", "右踝舒张压",
    ])
    worksheet.append(["1002", 168, 62, 118, 72, 121, 74, 132, 75, 130, 76])
    workbook.save(path)
    workbook.close()


def test_patient_xlsx_is_detected_from_content_even_when_renamed_csv(tmp_path):
    from medflow.physiology import load_patient_table

    xlsx_path = tmp_path / "patient.xlsx"
    disguised_path = tmp_path / "patient.csv"
    _write_patient_xlsx(xlsx_path)
    xlsx_path.rename(disguised_path)

    result = load_patient_table(disguised_path, case_id="1002")
    assert result["height_cm"] == 168
    assert result["left_arm_sbp"] == 118
    assert result["right_ankle_dbp"] == 76


def test_patient_semicolon_csv_is_supported(tmp_path):
    from medflow.physiology import load_patient_table

    patient_path = tmp_path / "patient.csv"
    patient_path.write_text(
        "病例号;身高(cm);体重(kg);左臂收缩压;左臂舒张压;右臂收缩压;右臂舒张压;左踝收缩压;左踝舒张压;右踝收缩压;右踝舒张压\n"
        "1002;168;62;118;72;121;74;132;75;130;76\n",
        encoding="utf-8-sig",
    )
    result = load_patient_table(patient_path, case_id="1002")
    assert result["weight_kg"] == 62
    assert result["right_arm_sbp"] == 121
