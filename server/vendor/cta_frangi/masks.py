# -*- coding: utf-8 -*-
"""身体、骨骼、边缘伪影与五体区掩膜。"""
import os
import numpy as np
from scipy import ndimage

from .config import (
    ABDOMEN_END_FRACTION,
    BODY_ERODE_MM,
    BODY_THRESHOLD_HU,
    BONE_CLOSE_MM,
    BONE_DILATE_MM,
    BONE_PRE_DILATE_MM,
    BORDER_MARGIN_PIXELS,
    LOWER_LEG_MARGIN_MM,
    REGION_ABDOMEN_PELVIS,
    REGION_CHEST,
    REGION_LOWER_LEG,
    REGION_PARAMS,
    REGION_THIGH,
    REGION_UPPER_LIMB,
    SEG_DIR,
    SLAB_MAX_SHORT_AXIS_MM,
    SLAB_MIN_BBOX_FRACTION,
    SLAB_MIN_FILL_RATIO,
    SLAB_MIN_LONG_AXIS_MM,
    THIGH_END_FRACTION,
    UPPER_LIMB_LATERAL_FRACTION,
)
from .gpu_ops import gpu_binary_dilation_exact
from .io_utils import case_name


def ellipsoid(radius_mm, spacing_xyz):
    if radius_mm <= 0:
        return np.ones((1, 1, 1), dtype=bool)
    sx, sy, sz = map(float, spacing_xyz)
    rx = max(1, int(np.ceil(radius_mm / sx)))
    ry = max(1, int(np.ceil(radius_mm / sy)))
    rz = max(1, int(np.ceil(radius_mm / sz)))
    z, y, x = np.ogrid[-rz:rz + 1, -ry:ry + 1, -rx:rx + 1]
    return (x * sx) ** 2 + (y * sy) ** 2 + (z * sz) ** 2 <= radius_mm ** 2

def print_count(name, mask):
    print('    ', name, '体素数：', int(np.count_nonzero(mask)))

def detect_border_slab_artifacts(mask, spacing_xyz):
    """
    在每张轴位切片中删除：
    - 接触图像边缘；
    - 包围盒很大；
    - 一边很长、一边较薄；
    - 内部填充率较高；
    的规则平板/矩形结构。
    """
    artifact = np.zeros_like(mask, dtype=bool)
    sx, sy, _ = map(float, spacing_xyz)
    height = mask.shape[1]
    width = mask.shape[2]
    total_pixels = height * width
    structure_2d = ndimage.generate_binary_structure(2, 2)
    for z_index in range(mask.shape[0]):
        labels, number = ndimage.label(mask[z_index], structure=structure_2d)
        if number == 0:
            continue
        for label_id, slices in enumerate(ndimage.find_objects(labels), start=1):
            if slices is None:
                continue
            y_slice, x_slice = slices
            local = labels[slices] == label_id
            area = int(np.count_nonzero(local))
            bbox_h = y_slice.stop - y_slice.start
            bbox_w = x_slice.stop - x_slice.start
            bbox_area = max(bbox_h * bbox_w, 1)
            touches_border = y_slice.start <= BORDER_MARGIN_PIXELS or x_slice.start <= BORDER_MARGIN_PIXELS or y_slice.stop >= height - BORDER_MARGIN_PIXELS or (x_slice.stop >= width - BORDER_MARGIN_PIXELS)
            bbox_fraction = bbox_area / float(total_pixels)
            fill_ratio = area / float(bbox_area)
            physical_h = bbox_h * sy
            physical_w = bbox_w * sx
            long_axis = max(physical_h, physical_w)
            short_axis = min(physical_h, physical_w)
            is_slab = touches_border and bbox_fraction >= SLAB_MIN_BBOX_FRACTION and (fill_ratio >= SLAB_MIN_FILL_RATIO) and (long_axis >= SLAB_MIN_LONG_AXIS_MM) and (short_axis <= SLAB_MAX_SHORT_AXIS_MM)
            if is_slab:
                artifact[z_index][labels == label_id] = True
    return artifact

def keep_large_body_components(mask, spacing_xyz):
    """
    身体掩码只保留最大的三维连通域，避免两侧规则背景结构被带入。
    """
    labels, number = ndimage.label(
        mask,
        structure=ndimage.generate_binary_structure(
            3,
            3,
        ),
    )

    if number == 0:
        return np.zeros_like(
            mask,
            dtype=bool,
        )

    sizes = np.bincount(
        labels.ravel()
    ).astype(np.int64)

    sizes[0] = 0

    largest_label = int(
        np.argmax(sizes)
    )

    largest_size = int(
        sizes[largest_label]
    )

    ordered = np.argsort(
        sizes
    )[::-1]

    top_sizes = [
        int(sizes[label_id])
        for label_id in ordered[:5]
        if (
            label_id != 0
            and sizes[label_id] > 0
        )
    ]

    print(
        '    身体连通域：原始',
        number,
        '个，仅保留最大连通域1个',
    )

    print(
        '    最大连通域体素数：',
        largest_size,
    )

    print(
        '    前5个连通域体素数：',
        top_sizes,
    )

    return labels == largest_label

def make_body_mask(ct_array, spacing_xyz):
    rough = ct_array > BODY_THRESHOLD_HU
    filled = np.zeros_like(rough, dtype=bool)
    structure_2d = ndimage.generate_binary_structure(2, 2)
    for z_index in range(rough.shape[0]):
        current = ndimage.binary_closing(rough[z_index], structure=structure_2d, iterations=2)
        filled[z_index] = ndimage.binary_fill_holes(current)
    artifact = detect_border_slab_artifacts(filled, spacing_xyz)
    cleaned = filled & ~artifact
    body = keep_large_body_components(cleaned, spacing_xyz)
    if BODY_ERODE_MM > 0:
        body = ndimage.binary_erosion(body, structure=ellipsoid(BODY_ERODE_MM, spacing_xyz))
    return (body, artifact)

def get_bone_paths(ct_filename):
    name = case_name(ct_filename)
    case_folder = os.path.join(SEG_DIR, name)

    # 新目录格式优先：seg/<病例号>/<病例号>.nii
    # 同时兼容旧格式：seg/<病例号>.nii
    search_folders = []
    if os.path.isdir(case_folder):
        search_folders.append(case_folder)
    search_folders.append(SEG_DIR)

    def find_mask(stem, mask_description):
        attempted = []
        for folder in search_folders:
            for extension in ('.nii', '.nii.gz'):
                path = os.path.join(folder, stem + extension)
                attempted.append(path)
                if os.path.isfile(path):
                    return path
        raise FileNotFoundError(
            '缺少'
            + mask_description
            + '，已检查：\n  '
            + '\n  '.join(attempted)
        )

    trunk_path = find_mask(name, '躯干骨掩码')
    lower_leg_path = find_mask(name + '_xiaotui', '小腿骨掩码')

    print('    躯干骨文件：', trunk_path)
    print('    小腿骨文件：', lower_leg_path)
    return trunk_path, lower_leg_path

def clean_bone_mask(mask, spacing_xyz):
    if BONE_CLOSE_MM <= 0:
        return mask.astype(bool)
    return ndimage.binary_closing(mask, structure=ellipsoid(BONE_CLOSE_MM, spacing_xyz))

def dilate_mask_by_region(mask, region_map, spacing_xyz):
    """
    对完整骨掩码先做全局轻微膨胀，再按体区追加安全边界。

    注意：不能先把骨掩码裁成每个体区再膨胀，否则体区交界处的膨胀会被截断。
    """
    if BONE_PRE_DILATE_MM > 0:
        pre_dilated = gpu_binary_dilation_exact(
            mask,
            ellipsoid(BONE_PRE_DILATE_MM, spacing_xyz),
            operation_name='bone_pre_dilation',
        )
    else:
        pre_dilated = mask.astype(bool)

    output = np.zeros_like(mask, dtype=bool)
    dilation_cache = {}
    for radius_mm in sorted(set(BONE_DILATE_MM.values())):
        dilated = gpu_binary_dilation_exact(
            pre_dilated,
            ellipsoid(radius_mm, spacing_xyz),
            operation_name='bone_margin_' + str(radius_mm) + 'mm',
        )
        dilation_cache[radius_mm] = dilated

    for region_id, radius_mm in BONE_DILATE_MM.items():
        output |= dilation_cache[radius_mm] & (region_map == region_id)

    return output, pre_dilated

def make_region_map(body, lower_leg_bone, ct_image):
    z_count = body.shape[0]
    physical_z = np.array([ct_image.TransformIndexToPhysicalPoint((0, 0, int(z_index)))[2] for z_index in range(z_count)], dtype=np.float64)
    body_slices = np.where(np.sum(body, axis=(1, 2)) > 0)[0]
    leg_slices = np.where(np.sum(lower_leg_bone, axis=(1, 2)) > 0)[0]
    if body_slices.size == 0:
        raise RuntimeError('身体掩码为空')
    if leg_slices.size == 0:
        raise RuntimeError('小腿骨掩码为空')
    superior_z = float(np.max(physical_z[body_slices]))
    leg_top_z = min(superior_z, float(np.max(physical_z[leg_slices])) + LOWER_LEG_MARGIN_MM)
    upper_height = superior_z - leg_top_z
    if upper_height <= 0:
        raise RuntimeError('身体与小腿物理位置异常')
    thigh_top_z = leg_top_z + THIGH_END_FRACTION * upper_height
    abdomen_top_z = leg_top_z + ABDOMEN_END_FRACTION * upper_height
    region_per_slice = np.zeros(z_count, dtype=np.uint8)
    region_per_slice[physical_z <= leg_top_z] = REGION_LOWER_LEG
    region_per_slice[(physical_z > leg_top_z) & (physical_z <= thigh_top_z)] = REGION_THIGH
    region_per_slice[(physical_z > thigh_top_z) & (physical_z <= abdomen_top_z)] = REGION_ABDOMEN_PELVIS
    region_per_slice[physical_z > abdomen_top_z] = REGION_CHEST
    region_map = np.broadcast_to(region_per_slice[:, None, None], body.shape).copy()
    region_map[~body] = 0
    for z_index in range(z_count):
        current_region = region_per_slice[z_index]
        if current_region not in (REGION_CHEST, REGION_ABDOMEN_PELVIS):
            continue
        coordinates = np.where(body[z_index])
        if coordinates[0].size == 0:
            continue
        x_min = int(np.min(coordinates[1]))
        x_max = int(np.max(coordinates[1]))
        width = x_max - x_min + 1
        if width < 10:
            continue
        left_limit = x_min + UPPER_LIMB_LATERAL_FRACTION * width
        right_limit = x_max - UPPER_LIMB_LATERAL_FRACTION * width
        x_grid = np.arange(body.shape[2])[None, :]
        lateral = (x_grid <= left_limit) | (x_grid >= right_limit)
        upper_limb_slice = body[z_index] & lateral
        region_map[z_index][upper_limb_slice] = REGION_UPPER_LIMB
    print('    区域边界：')
    print('      小腿上缘：', round(leg_top_z, 2), 'mm')
    print('      大腿上缘：', round(thigh_top_z, 2), 'mm')
    print('      腹盆上缘：', round(abdomen_top_z, 2), 'mm')
    for region_id, params in REGION_PARAMS.items():
        print('      ', params['name'], '体素：', int(np.count_nonzero(region_map == region_id)))
    return region_map
