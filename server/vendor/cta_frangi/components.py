# -*- coding: utf-8 -*-
"""血管连通域筛选、补洞、桥接、根归因与网络修补。"""
import numpy as np
from scipy import ndimage

from .config import (
    CHEST_SEEDED_MIN_LENGTH_MM,
    CHEST_SEEDED_MIN_MEAN_SCORE,
    CHEST_SEEDED_MIN_VOLUME_MM3,
    FINAL_NETWORK_CLOSE_MM,
    FINAL_NETWORK_CHUNK_SLICES,
    FINAL_NETWORK_HOLE_FILL_DISTANCE_MM,
    FINAL_SEED_LINK_MM,
    GAP_BRIDGE_MM_BY_REGION,
    GENERAL_SEEDED_MIN_LENGTH_MM,
    GENERAL_SEEDED_MIN_MEAN_SCORE,
    GENERAL_SEEDED_MIN_VOLUME_MM3,
    HOLE_FILL_DIRECT_MIN_AXES,
    HOLE_FILL_DISTANCE_MM,
    HOLE_FILL_ONE_AXIS_SCORE_FACTOR,
    HOLE_FILL_PADDING_MM,
    LARGE_VESSEL_HOLE_FILL_DISTANCE_MM,
    LARGE_VESSEL_SOLID_CLOSE_MM,
    MAX_COMPONENTS,
    REGION_CHEST,
    REGION_PARAMS,
    REGION_UPPER_LIMB,
    RELAXED_FACTOR,
    RELAXED_MIN_LINEARITY,
    SEEDED_MAX_SHEET_RATIO,
    SOLID_CLOSE_MM,
    STRONG_COMPONENT_FACTOR,
    UPPER_SEEDED_MIN_LENGTH_MM,
    UPPER_SEEDED_MIN_MEAN_SCORE,
    UPPER_SEEDED_MIN_VOLUME_MM3,
)
from .masks import ellipsoid


def component_shape_metrics(local_component, spacing_xyz):
    points = np.argwhere(local_component)
    if points.shape[0] < 5:
        return 0.0, np.inf
    if points.shape[0] > 5000:
        points = points[np.linspace(0, points.shape[0] - 1, 5000, dtype=np.int64)]
    sx, sy, sz = map(float, spacing_xyz)
    physical = np.column_stack((points[:, 2] * sx, points[:, 1] * sy, points[:, 0] * sz))
    covariance = np.cov(physical, rowvar=False)
    eigenvalues = np.sort(np.maximum(np.linalg.eigvalsh(covariance), 0.0))[::-1]
    elongation = float(eigenvalues[0] / (eigenvalues[1] + 1e-06))
    sheet_ratio = float(eigenvalues[1] / (eigenvalues[2] + 1e-06))
    return elongation, sheet_ratio

def get_component_main_region(local_component, region_values):
    values = region_values[local_component]
    values = values[values > 0]
    if values.size == 0:
        return 0
    counts = np.bincount(values.astype(np.int32), minlength=6)
    return int(np.argmax(counts[1:]) + 1)

def filter_components(
    weak,
    strong,
    score,
    region_map,
    general_seed_shell,
    chest_seed_shell,
    upper_seed_shell,
    spacing_xyz,
    relaxed=False,
    runtime_params=None,
):
    params_by_region = REGION_PARAMS if runtime_params is None else runtime_params
    connectivity = ndimage.generate_binary_structure(3, 1)
    labels, number = ndimage.label(weak, structure=connectivity)
    if number == 0:
        return np.zeros_like(weak, dtype=np.uint8)
    sx, sy, sz = map(float, spacing_xyz)
    voxel_volume = sx * sy * sz
    accepted = []
    rejected_sheet = 0
    rejected_shape = 0
    for label_id, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        local = labels[slices] == label_id
        count = int(np.count_nonzero(local))
        if count == 0:
            continue
        main_region = get_component_main_region(local, region_map[slices])
        if main_region == 0:
            continue
        params = params_by_region[main_region]
        volume = count * voxel_volume
        z_slice, y_slice, x_slice = slices
        length = max((x_slice.stop - x_slice.start) * sx, (y_slice.stop - y_slice.start) * sy, (z_slice.stop - z_slice.start) * sz)
        values = score[slices][local]
        max_score = float(np.max(values))
        mean_score = float(np.mean(values))
        linearity, sheet_ratio = component_shape_metrics(local, spacing_xyz)
        touches_strong = bool(np.any(strong[slices][local]))
        touches_general_seed = bool(np.any(general_seed_shell[slices][local]))
        touches_chest_seed = bool(np.any(chest_seed_shell[slices][local]))
        touches_upper_seed = bool(np.any(upper_seed_shell[slices][local]))
        if relaxed:
            factor = RELAXED_FACTOR
            shape_ok = (
                linearity >= max(RELAXED_MIN_LINEARITY, params['min_linearity'] * factor)
                and sheet_ratio <= params['max_sheet_ratio'] * 1.25
            )
            keep = (
                volume >= params['min_volume'] * factor
                and length >= params['min_length'] * factor
                and mean_score >= params['min_mean_score'] * factor
                and max_score >= params['min_max_score'] * factor
                and shape_ok
            )
        elif main_region == REGION_UPPER_LIMB and touches_upper_seed:
            keep = (
                volume >= UPPER_SEEDED_MIN_VOLUME_MM3
                and length >= UPPER_SEEDED_MIN_LENGTH_MM
                and mean_score >= UPPER_SEEDED_MIN_MEAN_SCORE
                and sheet_ratio <= SEEDED_MAX_SHEET_RATIO
            )
        elif main_region == REGION_CHEST and touches_chest_seed:
            keep = (
                volume >= CHEST_SEEDED_MIN_VOLUME_MM3
                and length >= CHEST_SEEDED_MIN_LENGTH_MM
                and mean_score >= CHEST_SEEDED_MIN_MEAN_SCORE
                and sheet_ratio <= SEEDED_MAX_SHEET_RATIO
            )
        elif touches_general_seed:
            keep = (
                volume >= GENERAL_SEEDED_MIN_VOLUME_MM3
                and length >= GENERAL_SEEDED_MIN_LENGTH_MM
                and mean_score >= GENERAL_SEEDED_MIN_MEAN_SCORE
                and sheet_ratio <= SEEDED_MAX_SHEET_RATIO
            )
        else:
            factor = STRONG_COMPONENT_FACTOR if touches_strong else 1.0
            required_linearity = params['min_linearity'] * (0.85 if touches_strong else 1.0)
            shape_ok = (
                linearity >= required_linearity
                and sheet_ratio <= params['max_sheet_ratio']
            )
            keep = (
                volume >= params['min_volume'] * factor
                and length >= params['min_length'] * factor
                and mean_score >= params['min_mean_score'] * factor
                and max_score >= params['min_max_score'] * factor
                and shape_ok
            )
        if sheet_ratio > (
            SEEDED_MAX_SHEET_RATIO
            if (touches_general_seed or touches_chest_seed or touches_upper_seed)
            else params['max_sheet_ratio'] * (1.25 if relaxed else 1.0)
        ):
            rejected_sheet += 1
        elif linearity < max(1.0, params['min_linearity'] * (RELAXED_FACTOR if relaxed else 0.85)):
            rejected_shape += 1
        if keep:
            seed_bonus = 1.6 if touches_upper_seed else 1.5 if touches_chest_seed else 1.25 if touches_general_seed else 1.0
            quality = (
                length
                * max(linearity, 1.0)
                * max(mean_score, 1e-06)
                * seed_bonus
                / max(np.sqrt(sheet_ratio), 1.0)
            )
            accepted.append((quality, label_id, main_region, touches_upper_seed, touches_chest_seed))
    accepted.sort(key=lambda item: item[0], reverse=True)
    accepted = accepted[:MAX_COMPONENTS]
    keep_labels = [item[1] for item in accepted]
    mode = '宽松' if relaxed else '严格'
    print('    ', mode, '连通域：原始', number, '个，保留', len(keep_labels), '个')
    print('      片状结构拒绝：', rejected_sheet, '个；线性不足拒绝：', rejected_shape, '个')
    for region_id, params in params_by_region.items():
        print('      ', params['name'], '：', sum((item[2] == region_id for item in accepted)))
    return np.isin(labels, keep_labels).astype(np.uint8)

def bridge_candidate_gaps_by_region(
    selected_mask,
    legitimate_root_mask,
    support_mask,
    region_map,
    spacing_xyz,
    gap_bridge_mm_by_region=None,
):
    """在合法血管网络附近按体区桥接小间隙，实际写入桥接体素。

    closing只用于候选+合法根的并集，新增体素还必须通过原V5.2的有效支持区。
    下肢半径稍大，用于恢复截图中因1–3个体素断点而与主干分离的真实分支；
    静脉根不参与，因此不会利用大静脉把周围噪声接入最终网络。
    """
    selected = selected_mask.astype(bool)
    roots = legitimate_root_mask.astype(bool)
    support = support_mask.astype(bool)
    base = selected | roots
    additions = np.zeros_like(selected, dtype=bool)

    configured_radii = (
        GAP_BRIDGE_MM_BY_REGION
        if gap_bridge_mm_by_region is None
        else gap_bridge_mm_by_region
    )
    radii = sorted(set(configured_radii.values()))
    for radius_mm in radii:
        target_regions = np.zeros_like(selected, dtype=bool)
        for region_id, configured_radius in configured_radii.items():
            if configured_radius == radius_mm:
                target_regions |= region_map == region_id
        closed = ndimage.binary_closing(
            base,
            structure=ellipsoid(radius_mm, spacing_xyz),
        )
        additions |= closed & ~base & support & target_regions
        del closed, target_regions

    bridged = selected | additions
    print('    小间隙桥接新增体素：', int(np.count_nonzero(additions)))
    return bridged.astype(np.uint8), additions.astype(np.uint8)

def clean_components_by_seed_attribution(
    selected_mask,
    artery_root_mask,
    vein_root_mask,
    neutral_root_mask,
    spacing_xyz,
    final_seed_link_mm=None,
):
    """按动脉根、静脉根和未归属三类清理V5.2候选。

    初筛仍使用V5.2的全部种子支持，因此不会先验损失下肢和末梢分支。
    最终把候选与三类大血管根各膨胀约1 mm后统一标记：
      1) 接触明确动脉根：保留；
      2) 同时接触动静脉根：动脉优先保留，避免误伤伴行动脉；
      3) 只接触明确静脉根：删除；
      4) 接触未分类非静脉根：为保持V5.2召回而保留；
      5) 不接触任何合法根：全部作为孤立分量删除。

    肺动脉只要在 artery_root_mask 中，就是合法独立根，不要求连接主动脉。
    """
    selected = selected_mask.astype(bool)
    empty = np.zeros_like(selected, dtype=np.uint8)
    if not np.any(selected):
        return empty, empty, empty

    artery_root = artery_root_mask.astype(bool)
    vein_root = vein_root_mask.astype(bool)
    neutral_root = neutral_root_mask.astype(bool)
    link_radius = (
        FINAL_SEED_LINK_MM
        if final_seed_link_mm is None
        else float(final_seed_link_mm)
    )
    link_structure = ellipsoid(link_radius, spacing_xyz)

    network_space = ndimage.binary_dilation(selected, structure=link_structure)
    for root in (artery_root, vein_root, neutral_root):
        if np.any(root):
            network_space |= ndimage.binary_dilation(root, structure=link_structure)

    network_labels, number = ndimage.label(
        network_space,
        structure=ndimage.generate_binary_structure(3, 3),
    )
    del network_space
    artery_label = np.zeros(number + 1, dtype=bool)
    vein_label = np.zeros(number + 1, dtype=bool)
    neutral_label = np.zeros(number + 1, dtype=bool)
    if np.any(artery_root):
        ids = np.unique(network_labels[artery_root])
        artery_label[ids[ids > 0]] = True
    if np.any(vein_root):
        ids = np.unique(network_labels[vein_root])
        vein_label[ids[ids > 0]] = True
    if np.any(neutral_root):
        ids = np.unique(network_labels[neutral_root])
        neutral_label[ids[ids > 0]] = True

    keep_label = np.zeros(number + 1, dtype=bool)
    vein_only_label = np.zeros(number + 1, dtype=bool)
    artery_rooted_count = 0
    both_rooted_count = 0
    neutral_rooted_count = 0
    vein_only_count = 0
    unrooted_removed_count = 0

    candidate_label_ids = np.unique(network_labels[selected])
    candidate_label_ids = candidate_label_ids[candidate_label_ids > 0]
    for label_id_value in candidate_label_ids:
        label_id = int(label_id_value)
        has_artery = bool(artery_label[label_id])
        has_vein = bool(vein_label[label_id])
        has_neutral = bool(neutral_label[label_id])
        if has_artery:
            keep_label[label_id] = True
            artery_rooted_count += 1
            if has_vein:
                both_rooted_count += 1
            continue
        if has_neutral:
            keep_label[label_id] = True
            neutral_rooted_count += 1
            continue
        if has_vein:
            vein_only_label[label_id] = True
            vein_only_count += 1
            continue

        unrooted_removed_count += 1

    selected_network_ids = network_labels
    cleaned = selected & keep_label[selected_network_ids]
    vein_only_removed = selected & vein_only_label[selected_network_ids]
    isolated_removed = selected & ~cleaned & ~vein_only_removed

    print('    种子归因连接空间：', number, '个连通域')
    print('      动脉根相关保留：', artery_rooted_count, '个')
    print('      其中动静脉同时相关、动脉优先：', both_rooted_count, '个')
    print('      未分类非静脉根相关保留：', neutral_rooted_count, '个')
    print('      仅静脉根相关删除：', vein_only_count, '个')
    print('      仅静脉根删除体素：', int(np.count_nonzero(vein_only_removed)))
    print('      未接入合法根的孤立分量删除：', unrooted_removed_count, '个')
    print('      孤立分量删除体素：', int(np.count_nonzero(isolated_removed)))

    return (
        cleaned.astype(np.uint8),
        vein_only_removed.astype(np.uint8),
        isolated_removed.astype(np.uint8),
    )

def expand_slices(slices, shape, padding_voxels):
    output = []
    for current, axis_size, padding in zip(slices, shape, padding_voxels):
        output.append(slice(max(0, current.start - padding), min(axis_size, current.stop + padding)))
    return tuple(output)

def fill_holes_along_axis(mask, axis):
    moved = np.moveaxis(mask, axis, 0)
    filled = np.zeros_like(moved, dtype=bool)
    for index in range(moved.shape[0]):
        filled[index] = ndimage.binary_fill_holes(moved[index])
    return np.moveaxis(filled, 0, axis)

def solidify_large_vessel_mask(mask, spacing_xyz, mask_name='大血管'):
    """
    将 ooki 大血管掩码变成实心掩码。

    先做保守闭运算，再检查三个正交方向上的二维孔洞。大血管掩码本来就是
    高可信解剖先验，因此单个方向确认且距离血管壁不超过限定值即可填入。
    """
    original = mask.astype(bool)
    if not np.any(original):
        return original.astype(np.uint8), np.zeros_like(original, dtype=np.uint8)

    if LARGE_VESSEL_SOLID_CLOSE_MM > 0:
        closed = ndimage.binary_closing(
            original,
            structure=ellipsoid(LARGE_VESSEL_SOLID_CLOSE_MM, spacing_xyz),
        )
        closed |= original
    else:
        closed = original.copy()

    # 完全封闭的三维小孔直接填充。
    solid = ndimage.binary_fill_holes(closed)

    votes = np.zeros_like(solid, dtype=np.uint8)
    for axis in (0, 1, 2):
        axis_filled = fill_holes_along_axis(solid, axis)
        votes += (axis_filled & ~solid).astype(np.uint8)

    sx, sy, sz = map(float, spacing_xyz)
    distance = ndimage.distance_transform_edt(
        ~solid,
        sampling=(sz, sy, sx),
    )
    axis_additions = (
        (votes >= 1)
        & (distance <= LARGE_VESSEL_HOLE_FILL_DISTANCE_MM)
    )
    solid |= axis_additions
    additions = solid & ~original

    print('    ', mask_name, '原始体素：', int(np.count_nonzero(original)))
    print('    ', mask_name, '实心化新增体素：', int(np.count_nonzero(additions)))
    print('    ', mask_name, '实心化后体素：', int(np.count_nonzero(solid)))
    return solid.astype(np.uint8), additions.astype(np.uint8)

def _chunked_binary_operation(
    mask,
    structure,
    operation,
    chunk_slices,
    operation_passes=1,
):
    """沿Z轴带halo执行局部形态学，避免创建全尺寸SciPy工作区。"""
    mask = np.asarray(mask, dtype=bool)
    output = np.zeros(mask.shape, dtype=bool)
    depth = int(mask.shape[0])
    chunk_slices = max(1, int(chunk_slices))
    radius_z = int(structure.shape[0] // 2)
    halo = max(1, radius_z * max(1, int(operation_passes)))
    total_chunks = int(np.ceil(depth / float(chunk_slices)))
    for chunk_index, core_start in enumerate(
        range(0, depth, chunk_slices),
        start=1,
    ):
        core_stop = min(depth, core_start + chunk_slices)
        read_start = max(0, core_start - halo)
        read_stop = min(depth, core_stop + halo)
        local = np.ascontiguousarray(mask[read_start:read_stop])
        local_result = operation(local, structure=structure)
        local_core_start = core_start - read_start
        local_core_stop = local_core_start + (core_stop - core_start)
        output[core_start:core_stop] = local_result[
            local_core_start:local_core_stop
        ]
        print(
            '      网络修补分块',
            str(chunk_index) + '/' + str(total_chunks),
            'Z=' + str(core_start) + ':' + str(core_stop),
            flush=True,
        )
        del local, local_result
    return output


def _accumulate_axis_hole_votes(repaired, votes, axis):
    """逐张二维切片累计填洞票数，不建立一幅全尺寸axis_filled副本。"""
    moved_repaired = np.moveaxis(repaired, axis, 0)
    moved_votes = np.moveaxis(votes, axis, 0)
    for index in range(moved_repaired.shape[0]):
        current = moved_repaired[index]
        filled = ndimage.binary_fill_holes(current)
        moved_votes[index] += (filled & ~current).astype(np.uint8)
    print('      二维填洞投票轴', axis, '完成', flush=True)


def repair_complete_vessel_network(
    mask,
    support,
    spacing_xyz,
    chunk_slices=None,
):
    """
    对大小血管合并后的完整网络做保守修补。

    与大血管实心化不同，这里只有至少两个正交方向都判定为孔洞时才填充，
    且新增体素必须位于原血管2.2 mm邻域和CTA有效支持区内，防止填满血管环路。
    """
    if chunk_slices is None:
        chunk_slices = FINAL_NETWORK_CHUNK_SLICES
    original = np.asarray(mask, dtype=bool)
    support = np.asarray(support, dtype=bool)
    repaired = original.copy()

    if FINAL_NETWORK_CLOSE_MM > 0:
        close_structure = ellipsoid(
            FINAL_NETWORK_CLOSE_MM,
            spacing_xyz,
        )
        # closing包含一次膨胀和一次腐蚀，所以Z halo使用两倍结构半径。
        closed = _chunked_binary_operation(
            repaired,
            close_structure,
            ndimage.binary_closing,
            chunk_slices,
            operation_passes=2,
        )
        repaired |= closed & support
        del closed

    votes = np.zeros_like(repaired, dtype=np.uint8)
    for axis in (0, 1, 2):
        _accumulate_axis_hole_votes(repaired, votes, axis)

    # distance_transform_edt在1003上会单独产生约3.7 GiB的float64距离图，
    # 内部还需要更大的临时工作区。半径阈值在离散网格上等价于使用同一
    # 物理椭球对repaired做膨胀，因此改为带halo的分块二值膨胀。
    near_structure = ellipsoid(
        FINAL_NETWORK_HOLE_FILL_DISTANCE_MM,
        spacing_xyz,
    )
    near_repaired = _chunked_binary_operation(
        repaired,
        near_structure,
        ndimage.binary_dilation,
        chunk_slices,
        operation_passes=1,
    )
    additions = votes >= 2
    additions &= support
    additions &= near_repaired
    additions &= ~repaired
    del votes, near_repaired
    repaired |= additions
    all_additions = repaired & ~original

    print('    完整网络修补前体素：', int(np.count_nonzero(original)))
    print('    完整网络修补新增体素：', int(np.count_nonzero(all_additions)))
    print('    完整网络修补后体素：', int(np.count_nonzero(repaired)))
    return repaired.astype(np.uint8), all_additions.astype(np.uint8)

def additive_hole_fill(
    selected_mask,
    fill_support,
    score,
    region_map,
    spacing_xyz,
    runtime_params=None,
):
    params_by_region = REGION_PARAMS if runtime_params is None else runtime_params
    selected = selected_mask.astype(bool)
    labels, number = ndimage.label(selected, structure=ndimage.generate_binary_structure(3, 3))
    additions = np.zeros_like(selected, dtype=bool)
    if number == 0:
        return (selected.astype(np.uint8), additions.astype(np.uint8))
    sx, sy, sz = map(float, spacing_xyz)
    padding_voxels = (max(1, int(np.ceil(HOLE_FILL_PADDING_MM / sz))), max(1, int(np.ceil(HOLE_FILL_PADDING_MM / sy))), max(1, int(np.ceil(HOLE_FILL_PADDING_MM / sx))))
    repaired_components = 0
    for label_id, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        expanded = expand_slices(slices, labels.shape, padding_voxels)
        local_component = labels[expanded] == label_id
        if not np.any(local_component):
            continue
        local_support = fill_support[expanded]
        local_score = score[expanded]
        local_region = region_map[expanded]
        votes = np.zeros_like(local_component, dtype=np.uint8)
        for axis in (0, 1, 2):
            axis_filled = fill_holes_along_axis(local_component, axis)
            votes += (axis_filled & ~local_component).astype(np.uint8)
        distance = ndimage.distance_transform_edt(~local_component, sampling=(sz, sy, sx))
        distance_limit = np.zeros_like(distance, dtype=np.float32)
        weak_limit = np.zeros_like(local_score, dtype=np.float32)
        for region_id, params in params_by_region.items():
            current = local_region == region_id
            distance_limit[current] = HOLE_FILL_DISTANCE_MM[region_id]
            weak_limit[current] = params['weak'] * HOLE_FILL_ONE_AXIS_SCORE_FACTOR
        direct_holes = votes >= HOLE_FILL_DIRECT_MIN_AXES
        one_axis_supported = (votes >= 1) & (local_score >= weak_limit)
        local_additions = (direct_holes | one_axis_supported) & local_support & (distance <= distance_limit)
        repaired_local = local_component | local_additions
        if SOLID_CLOSE_MM > 0:
            closed = ndimage.binary_closing(repaired_local, structure=ellipsoid(SOLID_CLOSE_MM, spacing_xyz))
            local_additions |= closed & ~repaired_local & local_support & (distance <= distance_limit)
        if np.any(local_additions):
            repaired_components += 1
            additions[expanded] |= local_additions
    repaired = selected | additions
    if not np.all(repaired[selected]):
        raise RuntimeError('补洞单调性检查失败：原血管体素被删除')
    print('    补洞涉及连通域：', repaired_components, '/', number)
    print('    补洞新增体素：', int(np.count_nonzero(additions)))
    return (repaired.astype(np.uint8), additions.astype(np.uint8))
