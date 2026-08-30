# -*- coding: utf-8 -*-
"""程序入口与运行前检查。"""
import os
import traceback

from .config import (
    CASE_NAMES,
    DICOM_ROOT,
    EXPECTED_OOKI_FILES,
    OOKI_DIR,
    OUTPUT_DIR,
    SEG_DIR,
)
from .gpu_ops import get_gpu_backend
from .pipeline import process_case


def discover_case_folders(dicom_root=DICOM_ROOT, case_names=CASE_NAMES):
    """遍历DICOM根目录并返回 ``[(病例名, 病例目录), ...]``。

    所有以 ``output`` 开头的历史输出目录都不会被当作输入病例。
    """
    if not os.path.isdir(dicom_root):
        raise FileNotFoundError(
            'DICOM根目录不存在：' + dicom_root
        )

    if case_names is None:
        requested = None
    elif isinstance(case_names, str):
        requested = {case_names}
    else:
        requested = {
            str(name)
            for name in case_names
        }

    output_absolute = os.path.abspath(OUTPUT_DIR)
    output_folder_name = os.path.basename(
        os.path.normpath(OUTPUT_DIR)
    )
    cases = []

    for folder_name in sorted(os.listdir(dicom_root)):
        folder_path = os.path.join(
            dicom_root,
            folder_name,
        )

        if not os.path.isdir(folder_path):
            continue

        if (
            folder_name == output_folder_name
            or os.path.abspath(folder_path) == output_absolute
            or folder_name.lower().startswith('output')
        ):
            continue

        if requested is not None and folder_name not in requested:
            continue

        cases.append(
            (folder_name, folder_path)
        )

    if not cases:
        raise RuntimeError(
            'DICOM根目录中没有发现待处理病例文件夹：'
            + dicom_root
        )

    if requested is not None:
        discovered = {
            case_name
            for case_name, _ in cases
        }
        missing = sorted(requested - discovered)
        if missing:
            raise FileNotFoundError(
                '没有找到指定病例文件夹：'
                + str(missing)
            )

    return cases


def validate_case_inputs(case_name):
    """检查原处理逻辑所需的病例级seg和ooki目录。"""
    seg_case_dir = os.path.join(
        SEG_DIR,
        case_name,
    )
    ooki_case_dir = os.path.join(
        OOKI_DIR,
        case_name,
    )

    for description, folder in (
        ('seg病例目录', seg_case_dir),
        ('ooki病例目录', ooki_case_dir),
    ):
        if not os.path.isdir(folder):
            raise FileNotFoundError(
                case_name
                + '缺少'
                + description
                + '：'
                + folder
            )

    ooki_files = {
        filename.lower()
        for filename in os.listdir(ooki_case_dir)
        if (
            filename.lower().endswith('.nii')
            or filename.lower().endswith('.nii.gz')
        )
    }
    missing = sorted(
        EXPECTED_OOKI_FILES
        - ooki_files
    )
    unexpected = sorted(
        ooki_files
        - EXPECTED_OOKI_FILES
    )

    if missing or unexpected:
        raise RuntimeError(
            case_name
            + '的ooki血管文件不符合预期。'
            + '\n  缺少：'
            + str(missing)
            + '\n  多出：'
            + str(unexpected)
        )

    print(
        '  ',
        case_name,
        'ooki血管文件检查通过：16个',
    )


def process_all_cases(
    dicom_root=DICOM_ROOT,
    case_names=CASE_NAMES,
):
    """发现病例并逐例调用 :func:`process_case`。"""
    for folder in (
        SEG_DIR,
        OOKI_DIR,
    ):
        if not os.path.isdir(folder):
            raise FileNotFoundError(
                '目录不存在：' + folder
            )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    print('=' * 72)
    print('CTA血管 V5.2 Adaptive：上下身独立重算')
    print('共享DICOM/Frangi，上下身分别筛选、归因、修补；不读取历史结果')
    print('DICOM根目录：', dicom_root)
    print('seg根目录：', SEG_DIR)
    print('ooki根目录：', OOKI_DIR)
    print('输出根目录：', OUTPUT_DIR)
    print('=' * 72)

    # 必须真正通过GPU kernel自检才开始处理
    get_gpu_backend()

    cases = discover_case_folders(
        dicom_root,
        case_names,
    )

    print(
        '发现病例：',
        [case_name for case_name, _ in cases],
    )

    for case_name, dicom_dir in cases:
        validate_case_inputs(case_name)

        try:
            process_case(
                case_name,
                dicom_dir,
            )

        except Exception as error:
            print(
                '[失败]',
                case_name,
                '：',
                error,
                flush=True,
            )
            traceback.print_exc()
            raise

    print('\n' + '=' * 72)
    print('全部病例处理结束')
    print('=' * 72)

    return [
        case_name
        for case_name, _ in cases
    ]


def main():
    process_all_cases()
