# -*- coding: utf-8 -*-
"""上下身独立重算所需的分界、器官抑制、融合与质量控制。"""

import numpy as np
from scipy import ndimage

from .config import (
    LOWER_BRANCH_MIN_EACH_SIDE_VOXELS,
    LOWER_BRANCH_MIN_LOWER_LEG_VOXELS,
    LOWER_BRANCH_MIN_TOTAL_VOXELS,
    REGION_LOWER_LEG,
    SEMANTIC_ORGAN_MAX_BODY_FRACTION,
    SEMANTIC_ORGAN_MIN_PRESENT_LABELS,
    SEMANTIC_ORGAN_MIN_VOLUME_LITRE,
    UPPER_LOWER_OVERLAP_MM,
    UPPER_LOWER_SPLIT_SUPERIOR_TO_ILIAC_MM,
    UPPER_ORGAN_ARTERY_PROTECT_MM,
    UPPER_ORGAN_EDGE_MARGIN_MM,
    UPPER_ORGAN_MAX_REMOVAL_FRACTION,
    UPPER_ORGAN_TRUSTED_INTENSITY_FRACTION,
    UPPER_ORGAN_TRUSTED_MIN_HU,
    UPPER_ORGAN_TRUSTED_SCORE_FACTOR,
    UPPER_ORGAN_TRUSTED_TUBULARITY_MIN,
)


def _ellipsoid(radius_mm, spacing_xyz):
    """局部结构元素，避免双支路质控模块依赖影像I/O。"""
    if radius_mm <= 0:
        return np.ones((1, 1, 1), dtype=bool)
    sx, sy, sz = map(float, spacing_xyz)
    rx = max(1, int(np.ceil(radius_mm / sx)))
    ry = max(1, int(np.ceil(radius_mm / sy)))
    rz = max(1, int(np.ceil(radius_mm / sz)))
    z, y, x = np.ogrid[-rz:rz + 1, -ry:ry + 1, -rx:rx + 1]
    return (
        (x * sx) ** 2
        + (y * sy) ** 2
        + (z * sz) ** 2
        <= radius_mm ** 2
    )


def _slice_physical_z(ct_image, z_count):
    return np.asarray(
        [
            ct_image.TransformIndexToPhysicalPoint((0, 0, int(index)))[2]
            for index in range(z_count)
        ],
        dtype=np.float64,
    )


def make_upper_lower_ownership(body, iliac_mask, ct_image):
    """根据髂动脉自动建立上身、下身和重叠区。

    下身支路包含髂动脉最高点以上 ``12 mm``，并再与上身形成 ``30 mm``
    重叠。两个所有权掩码的并集必须逐体素覆盖身体。
    """
    body = np.asarray(body, dtype=bool)
    iliac = np.asarray(iliac_mask, dtype=bool) & body
    if body.shape != iliac.shape:
        raise ValueError('身体掩码和髂动脉掩码尺寸不一致')
    iliac_indices = np.where(iliac)
    if iliac_indices[0].size == 0:
        raise RuntimeError('双侧髂动脉掩码为空，不能确定上下身分界')

    physical_z = _slice_physical_z(ct_image, body.shape[0])
    iliac_z = physical_z[iliac_indices[0]]
    split_z = (
        float(np.max(iliac_z))
        + float(UPPER_LOWER_SPLIT_SUPERIOR_TO_ILIAC_MM)
    )
    half_overlap = float(UPPER_LOWER_OVERLAP_MM) / 2.0
    lower_slices = physical_z <= split_z + half_overlap
    upper_slices = physical_z >= split_z - half_overlap
    lower_owner = body & lower_slices[:, None, None]
    upper_owner = body & upper_slices[:, None, None]
    overlap = lower_owner & upper_owner

    if np.any(body & ~(upper_owner | lower_owner)):
        raise RuntimeError('上下身所有权没有完整覆盖身体')
    if not np.all(lower_owner[iliac]):
        raise RuntimeError('下身支路没有完整包含髂动脉')
    if not np.any(overlap & iliac):
        raise RuntimeError('髂动脉没有落入上下身重叠区')

    print('    上下身自动分界：')
    print('      髂动脉最高点：', round(float(np.max(iliac_z)), 2), 'mm')
    print('      分界中心：', round(split_z, 2), 'mm')
    print('      重叠宽度：', round(float(UPPER_LOWER_OVERLAP_MM), 2), 'mm')
    print('      上身所有权体素：', int(np.count_nonzero(upper_owner)))
    print('      下身所有权体素：', int(np.count_nonzero(lower_owner)))
    print('      重叠区体素：', int(np.count_nonzero(overlap)))
    return upper_owner, lower_owner, overlap, split_z


def validate_semantic_organ_mask(
    semantic_organ_raw,
    labels_present,
    volume_litre,
    body,
):
    """在分割前验证语义器官掩码，异常时直接停止。"""
    body = np.asarray(body, dtype=bool)
    organ = np.asarray(semantic_organ_raw, dtype=bool) & body
    body_count = max(int(np.count_nonzero(body)), 1)
    body_fraction = int(np.count_nonzero(organ)) / float(body_count)
    if len(labels_present) < int(SEMANTIC_ORGAN_MIN_PRESENT_LABELS):
        raise RuntimeError(
            '语义器官标签不足，实际命中：' + str(list(labels_present))
        )
    if float(volume_litre) < float(SEMANTIC_ORGAN_MIN_VOLUME_LITRE):
        raise RuntimeError(
            '语义器官体积过小：'
            + str(round(float(volume_litre), 3))
            + ' L'
        )
    if body_fraction > float(SEMANTIC_ORGAN_MAX_BODY_FRACTION):
        raise RuntimeError(
            '语义器官占身体比例异常：'
            + str(round(body_fraction * 100.0, 3))
            + '%'
        )
    print(
        '    语义器官占身体比例：',
        round(body_fraction * 100.0, 3),
        '%',
    )
    return organ


def _expanded_object_slices(mask, padding_zyx):
    coordinates = np.where(mask)
    if coordinates[0].size == 0:
        return None
    slices = []
    for axis, padding in enumerate(padding_zyx):
        start = max(0, int(np.min(coordinates[axis])) - int(padding))
        stop = min(
            mask.shape[axis],
            int(np.max(coordinates[axis])) + int(padding) + 1,
        )
        slices.append(slice(start, stop))
    return tuple(slices)


def suppress_upper_organ_edges(
    upper_small_vessels,
    semantic_organ_mask,
    upper_owner,
    artery_large_mask,
    ct_array,
    tubularity_weight,
    score,
    region_map,
    spacing_xyz,
    runtime_params,
):
    """只修改上身支路，删除明确器官及其边缘的低可信候选。

    该函数在上身根归因完成后执行，因此删除器官边缘不会触发第二次
    “未接根分量清空”。下身支路没有作为参数传入，物理上不可能被修改。
    """
    upper = np.asarray(upper_small_vessels, dtype=bool)
    owner = np.asarray(upper_owner, dtype=bool)
    organ = np.asarray(semantic_organ_mask, dtype=bool) & owner
    artery = np.asarray(artery_large_mask, dtype=bool)
    if not (
        upper.shape
        == owner.shape
        == organ.shape
        == artery.shape
        == np.asarray(ct_array).shape
    ):
        raise ValueError('上身器官抑制输入尺寸不一致')

    cleaned = upper.copy()
    removed = np.zeros_like(upper, dtype=bool)
    organ_zone = np.zeros_like(upper, dtype=bool)
    if not np.any(organ):
        print('    上身所有权内没有语义器官，不执行器官边缘抑制')
        return cleaned.astype(np.uint8), removed.astype(np.uint8), organ_zone

    organ_structure = _ellipsoid(
        float(UPPER_ORGAN_EDGE_MARGIN_MM),
        spacing_xyz,
    )
    artery_structure = _ellipsoid(
        float(UPPER_ORGAN_ARTERY_PROTECT_MM),
        spacing_xyz,
    )
    padding = (
        max(organ_structure.shape[0], artery_structure.shape[0]) // 2,
        max(organ_structure.shape[1], artery_structure.shape[1]) // 2,
        max(organ_structure.shape[2], artery_structure.shape[2]) // 2,
    )
    local_slices = _expanded_object_slices(organ, padding)
    if local_slices is None:
        return cleaned.astype(np.uint8), removed.astype(np.uint8), organ_zone

    local_organ = organ[local_slices]
    local_owner = owner[local_slices]
    local_zone = (
        ndimage.binary_dilation(local_organ, structure=organ_structure)
        & local_owner
    )
    organ_zone[local_slices] = local_zone
    local_candidate = cleaned[local_slices] & local_zone
    artery_protected = ndimage.binary_dilation(
        artery[local_slices],
        structure=artery_structure,
    )

    local_regions = region_map[local_slices]
    strong_limit = np.zeros(local_zone.shape, dtype=np.float32)
    intensity_limit = np.full(
        local_zone.shape,
        float(UPPER_ORGAN_TRUSTED_MIN_HU),
        dtype=np.float32,
    )
    for region_id, params in runtime_params.items():
        current = local_regions == int(region_id)
        if not np.any(current):
            continue
        strong_limit[current] = (
            float(params['strong'])
            * float(UPPER_ORGAN_TRUSTED_SCORE_FACTOR)
        )
        adaptive_hu = (
            float(params['min_hu'])
            + float(UPPER_ORGAN_TRUSTED_INTENSITY_FRACTION)
            * (
                float(params['full_hu'])
                - float(params['min_hu'])
            )
        )
        intensity_limit[current] = max(
            float(UPPER_ORGAN_TRUSTED_MIN_HU),
            adaptive_hu,
        )
    trusted_vessel = (
        (
            tubularity_weight[local_slices]
            >= float(UPPER_ORGAN_TRUSTED_TUBULARITY_MIN)
        )
        & (score[local_slices] >= strong_limit)
        & (ct_array[local_slices] >= intensity_limit)
    )
    local_removed = (
        local_candidate
        & ~artery_protected
        & ~trusted_vessel
    )
    cleaned_local = cleaned[local_slices]
    removed_local = removed[local_slices]
    cleaned_local[local_removed] = False
    removed_local[local_removed] = True

    original_upper_count = max(int(np.count_nonzero(upper)), 1)
    removed_count = int(np.count_nonzero(removed))
    removal_fraction = removed_count / float(original_upper_count)
    if np.any(removed & ~owner):
        raise RuntimeError('器官抑制越过上身所有权边界')
    if np.any(removed & artery):
        raise RuntimeError('器官抑制误删ooki明确动脉')
    if removal_fraction > float(UPPER_ORGAN_MAX_REMOVAL_FRACTION):
        raise RuntimeError(
            '上身器官抑制删除比例异常：'
            + str(round(removal_fraction * 100.0, 3))
            + '%'
        )
    print('    上身器官边缘候选：', int(np.count_nonzero(upper & organ_zone)))
    print('    上身器官边缘删除：', removed_count)
    print(
        '    上身器官删除比例：',
        round(removal_fraction * 100.0, 3),
        '%',
    )
    return cleaned.astype(np.uint8), removed.astype(np.uint8), organ_zone


def validate_lower_branch_recall(
    lower_small_vessels,
    lower_owner,
    region_map,
    side_map,
):
    """发现整条腿被清空时拒绝保存，不改变任何分割体素。"""
    lower = (
        np.asarray(lower_small_vessels, dtype=bool)
        & np.asarray(lower_owner, dtype=bool)
    )
    lower_leg = lower & (np.asarray(region_map) == REGION_LOWER_LEG)
    total_count = int(np.count_nonzero(lower))
    lower_leg_count = int(np.count_nonzero(lower_leg))
    side_counts = {
        side_id: int(np.count_nonzero(lower_leg & (side_map == side_id)))
        for side_id in (1, 2)
    }
    errors = []
    if total_count < int(LOWER_BRANCH_MIN_TOTAL_VOXELS):
        errors.append(
            '下身总小血管'
            + str(total_count)
            + '<'
            + str(LOWER_BRANCH_MIN_TOTAL_VOXELS)
        )
    if lower_leg_count < int(LOWER_BRANCH_MIN_LOWER_LEG_VOXELS):
        errors.append(
            '小腿小血管'
            + str(lower_leg_count)
            + '<'
            + str(LOWER_BRANCH_MIN_LOWER_LEG_VOXELS)
        )
    for side_id, count in side_counts.items():
        if count < int(LOWER_BRANCH_MIN_EACH_SIDE_VOXELS):
            errors.append(
                '小腿侧'
                + str(side_id)
                + '='
                + str(count)
                + '<'
                + str(LOWER_BRANCH_MIN_EACH_SIDE_VOXELS)
            )
    print('    下身小血管体素：', total_count)
    print('    小腿小血管体素：', lower_leg_count)
    print('    左右小腿小血管：', side_counts)
    if errors:
        raise RuntimeError(
            '下身完整性检查失败，拒绝保存：' + '；'.join(errors)
        )
    print('    下身完整性检查：通过')
    return {
        'total': total_count,
        'lower_leg': lower_leg_count,
        'side_1': side_counts[1],
        'side_2': side_counts[2],
    }


def merge_independent_branches(upper_result, lower_result, upper_owner, lower_owner):
    """融合两条本次重算支路；重叠区天然取并集。"""
    upper = np.asarray(upper_result, dtype=bool)
    lower = np.asarray(lower_result, dtype=bool)
    upper_owner = np.asarray(upper_owner, dtype=bool)
    lower_owner = np.asarray(lower_owner, dtype=bool)
    if np.any(upper & ~upper_owner):
        raise RuntimeError('上身支路结果越过所有权边界')
    if np.any(lower & ~lower_owner):
        raise RuntimeError('下身支路结果越过所有权边界')
    merged = upper | lower
    if not np.all(merged[lower]):
        raise RuntimeError('上下身融合导致下身体素丢失')
    return merged.astype(np.uint8)


def count_mask_union_voxels(*masks):
    """统计多个二值掩膜并集，兼容bool和uint8且只保留一幅临时数组。"""
    if not masks:
        return 0
    union = np.array(masks[0], dtype=bool, copy=True)
    for mask in masks[1:]:
        current = np.asarray(mask)
        if current.shape != union.shape:
            raise ValueError('并集统计的掩膜尺寸不一致')
        np.logical_or(union, current, out=union)
    return int(np.count_nonzero(union))
