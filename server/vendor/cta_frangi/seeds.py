# -*- coding: utf-8 -*-
"""ooki大血管分类、读取与种子壳层生成。"""
import os
import numpy as np
import SimpleITK as sitk

from .config import (
    ARTERY_FILENAME_KEYWORDS,
    CHEST_ALL_SEED_FILES,
    OOKI_DIR,
    PULMONARY_SUPPORT_FILENAME_KEYWORDS,
    UPPER_SEED_FILES,
    VEIN_FILENAME_KEYWORDS,
)
from .gpu_ops import gpu_binary_dilation_exact
from .io_utils import case_name, is_nifti, load_binary_mask
from .masks import ellipsoid


def get_ooki_folder(ct_filename):
    case_folder = os.path.join(OOKI_DIR, case_name(ct_filename))
    if os.path.isdir(case_folder):
        return case_folder
    return OOKI_DIR

def classify_ooki_vessel(filename):
    """按文件名区分明确静脉、明确动脉和未分类大血管。"""
    lower = filename.lower()
    if any(keyword in lower for keyword in PULMONARY_SUPPORT_FILENAME_KEYWORDS):
        return 'pulmonary_support'
    if any(keyword in lower for keyword in VEIN_FILENAME_KEYWORDS):
        return 'vein'
    if any(keyword in lower for keyword in ARTERY_FILENAME_KEYWORDS):
        return 'artery'
    return 'unknown'

def load_large_vessels_and_seeds(ct_filename, ct_image):
    folder = get_ooki_folder(ct_filename)
    files = [filename for filename in sorted(os.listdir(folder)) if is_nifti(filename) and os.path.isfile(os.path.join(folder, filename))]
    if not files:
        raise FileNotFoundError('ooki目录中没有NIfTI掩码：' + folder)
    shape = sitk.GetArrayFromImage(ct_image).shape
    artery_large = np.zeros(shape, dtype=bool)
    vein_large = np.zeros(shape, dtype=bool)
    unknown_large = np.zeros(shape, dtype=bool)
    pulmonary_support = np.zeros(shape, dtype=bool)
    upper_seed = np.zeros(shape, dtype=bool)
    chest_all_seed = np.zeros(shape, dtype=bool)
    artery_loaded = []
    vein_loaded = []
    unknown_loaded = []
    pulmonary_support_loaded = []
    upper_loaded = []
    chest_all_loaded = []
    for filename in files:
        current = load_binary_mask(os.path.join(folder, filename), ct_image)
        vessel_class = classify_ooki_vessel(filename)
        filename_lower = filename.lower()
        if vessel_class == 'pulmonary_support':
            pulmonary_support |= current
            pulmonary_support_loaded.append(filename)
        elif vessel_class == 'vein':
            vein_large |= current
            vein_loaded.append(filename)
        elif vessel_class == 'artery':
            artery_large |= current
            artery_loaded.append(filename)
        else:
            # 为保持5.2的大血管完整性，未分类且不含静脉关键词的掩膜仍并入Complete；
            # 但它绝不作为正种子，防止未知静脉放宽Frangi阈值。
            unknown_large |= current
            unknown_loaded.append(filename)

        if vessel_class == 'artery' and filename_lower in UPPER_SEED_FILES:
            upper_seed |= current
            upper_loaded.append(filename)
        # 初始候选阶段复现V5.2：胸部宽松支持仍包含原版列出的静脉种子。
        # 最终动静脉归因使用独立的 artery_large / vein_large，不会把这里直接当动脉。
        if filename_lower in CHEST_ALL_SEED_FILES:
            chest_all_seed |= current
            chest_all_loaded.append(filename)

    if not artery_loaded:
        raise RuntimeError('ooki中没有识别到动脉掩膜，请检查ARTERY_FILENAME_KEYWORDS')
    print('  ooki掩膜总数：', len(files), '个')
    print('    明确动脉（可作正种子）：', artery_loaded)
    print('    明确大静脉（只作负掩膜）：', vein_loaded)
    print('    肺血管恢复支撑（不回并大静脉掩膜）：', pulmonary_support_loaded)
    print('    未分类（保留到Complete但不作种子）：', unknown_loaded)
    print('  上肢V5.2宽松种子：', upper_loaded)
    print('  胸部V5.2宽松种子（仅初筛）：', chest_all_loaded)
    if unknown_loaded:
        print('  [提醒] 若未分类列表中有静脉，请把对应关键词加入VEIN_FILENAME_KEYWORDS')

    return (
        artery_large,
        vein_large,
        unknown_large,
        pulmonary_support,
        upper_seed,
        chest_all_seed,
    )


def load_iliac_artery_transition_mask(ct_filename, ct_image):
    """读取双侧髂动脉，专用于自动确定上下身分界与重叠区。"""
    folder = get_ooki_folder(ct_filename)
    required = (
        'iliac_artery_left.nii.gz',
        'iliac_artery_right.nii.gz',
    )
    shape = sitk.GetArrayFromImage(ct_image).shape
    combined = np.zeros(shape, dtype=bool)
    loaded = []
    missing = []
    for filename in required:
        path = os.path.join(folder, filename)
        if not os.path.isfile(path):
            missing.append(path)
            continue
        current = load_binary_mask(path, ct_image)
        if not np.any(current):
            raise RuntimeError('髂动脉过渡掩码为空：' + path)
        combined |= current
        loaded.append(filename)
    if missing:
        raise FileNotFoundError(
            '上下身独立重算需要双侧髂动脉掩码，缺少：\n  '
            + '\n  '.join(missing)
        )
    print('  上下身分界髂动脉：', loaded)
    print('    髂动脉过渡体素：', int(np.count_nonzero(combined)))
    return combined

def make_seed_shell(seed_mask, spacing_xyz, inner_mm, outer_mm):
    if not np.any(seed_mask):
        return np.zeros_like(seed_mask, dtype=bool)
    inner = gpu_binary_dilation_exact(
        seed_mask,
        ellipsoid(inner_mm, spacing_xyz),
        operation_name='seed_shell_inner_' + str(inner_mm) + 'mm',
    )
    outer = gpu_binary_dilation_exact(
        seed_mask,
        ellipsoid(outer_mm, spacing_xyz),
        operation_name='seed_shell_outer_' + str(outer_mm) + 'mm',
    )
    return outer & ~inner
