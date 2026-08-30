# -*- coding: utf-8 -*-
"""单病例15步CTA血管处理流程。"""
import gc
import os
import time
from copy import deepcopy
import numpy as np
import SimpleITK as sitk

from .adaptive import (
    calibrate_contrast,
    calibrate_intensity_and_response,
    calibrate_score_thresholds,
    make_left_right_map,
    save_adaptive_report,
    validate_runtime_parameters,
)
from .config import (
    CHEST_SEED_OUTER_MM,
    FINAL_SEED_LINK_MM,
    GAP_BRIDGE_MM_BY_REGION,
    GENERAL_SEED_OUTER_MM,
    LARGE_VESSEL_REMOVE_MM,
    LOWER_LEG_BONE_LABELS,
    MAX_CANDIDATE_HU,
    MIN_TUBULARITY_WEIGHT,
    MINIMAL_OUTPUTS,
    OUTPUT_DIR,
    OVERWRITE,
    PLATE_SUPPRESSION_WEIGHT,
    REGION_CHEST,
    REGION_PARAMS,
    REGION_UPPER_LIMB,
    SAVE_DICOM_DIRECT_CT,
    SEED_SHELL_INNER_MM,
    SEMANTIC_ORGAN_LABELS,
    TRUNK_BONE_LABELS,
    UPPER_SEED_OUTER_MM,
)
from .components import (
    additive_hole_fill,
    bridge_candidate_gaps_by_region,
    clean_components_by_seed_attribution,
    filter_components,
    repair_complete_vessel_network,
    solidify_large_vessel_mask,
)
from .gpu_ops import gpu_binary_dilation_exact
from .io_utils import (
    load_selected_labels,
    load_selected_labels_with_presence,
    read_dicom_ct,
    save_array,
)
from .masks import (
    clean_bone_mask,
    dilate_mask_by_region,
    ellipsoid,
    get_bone_paths,
    make_body_mask,
    make_region_map,
    print_count,
)
from .seeds import (
    load_iliac_artery_transition_mask,
    load_large_vessels_and_seeds,
    make_seed_shell,
)
from .upper_lower import (
    count_mask_union_voxels,
    make_upper_lower_ownership,
    merge_independent_branches,
    suppress_upper_organ_edges,
    validate_lower_branch_recall,
    validate_semantic_organ_mask,
)
from .vesselness import (
    calculate_frangi,
    calculate_gradient_weight,
    calculate_local_contrast,
    calculate_score,
    make_hysteresis_masks,
    normalize_response_by_region,
    parameter_map,
)


def _memory_status(label):
    """打印当前RSS和历史峰值；Linux /proc不可用时静默跳过。"""
    values = {}
    try:
        with open('/proc/self/status', 'r', encoding='utf-8') as stream:
            for line in stream:
                if line.startswith(('VmRSS:', 'VmHWM:')):
                    key, raw_value = line.split(':', 1)
                    values[key] = raw_value.strip()
    except OSError:
        return
    print(
        '    [内存]',
        label,
        'RSS=' + values.get('VmRSS', '未知'),
        '峰值=' + values.get('VmHWM', '未知'),
        flush=True,
    )


def _run_small_vessel_branch(
    branch_name,
    owner,
    weak,
    strong,
    score,
    region_map,
    general_seed_shell,
    chest_seed_shell,
    upper_seed_shell,
    fill_support,
    artery_large_solid,
    vein_large_solid,
    unknown_large_solid,
    pulmonary_support_solid,
    spacing,
    runtime_params,
    adaptive_bridge_radii,
    adaptive_seed_link_mm,
):
    """在给定所有权内完整执行附件原有的第10～12步。"""
    owner = np.asarray(owner, dtype=bool)
    print('    [' + branch_name + '] strict/relaxed连通域筛选')
    branch_weak = np.asarray(weak, dtype=bool) & owner
    branch_strong = np.asarray(strong, dtype=bool) & owner
    # 候选和支持区已经被owner硬裁切，评分可直接只读复用，避免为每条
    # 支路额外复制一幅接近2 GB的float32全身数组。
    branch_score = score
    branch_general_seed = np.asarray(general_seed_shell, dtype=bool) & owner
    branch_chest_seed = np.asarray(chest_seed_shell, dtype=bool) & owner
    branch_upper_seed = np.asarray(upper_seed_shell, dtype=bool) & owner
    branch_support = np.asarray(fill_support, dtype=bool) & owner

    strict = filter_components(
        branch_weak,
        branch_strong,
        branch_score,
        region_map,
        branch_general_seed,
        branch_chest_seed,
        branch_upper_seed,
        spacing,
        relaxed=False,
        runtime_params=runtime_params,
    )
    relaxed = filter_components(
        branch_weak,
        branch_strong,
        branch_score,
        region_map,
        branch_general_seed,
        branch_chest_seed,
        branch_upper_seed,
        spacing,
        relaxed=True,
        runtime_params=runtime_params,
    )
    base_final = (
        strict.astype(bool) | relaxed.astype(bool)
    ).astype(np.uint8)
    print_count(branch_name + '补洞前', base_final)
    filled, hole_additions = additive_hole_fill(
        base_final,
        branch_support,
        branch_score,
        region_map,
        spacing,
        runtime_params,
    )
    if np.any(filled.astype(bool) & ~owner):
        raise RuntimeError(branch_name + '补洞越过所有权边界')

    branch_artery = np.asarray(artery_large_solid, dtype=bool) & owner
    branch_vein = np.asarray(vein_large_solid, dtype=bool) & owner
    branch_unknown = np.asarray(unknown_large_solid, dtype=bool) & owner
    branch_pulmonary = np.asarray(pulmonary_support_solid, dtype=bool) & owner
    legitimate_roots = branch_artery | branch_unknown | branch_pulmonary
    bridged, bridge_additions = bridge_candidate_gaps_by_region(
        filled,
        legitimate_roots,
        branch_support,
        region_map,
        spacing,
        adaptive_bridge_radii,
    )
    small, vein_removed, isolated_removed = (
        clean_components_by_seed_attribution(
            bridged,
            branch_artery,
            branch_vein,
            branch_unknown | branch_pulmonary,
            spacing,
            adaptive_seed_link_mm,
        )
    )
    small = small.astype(bool) & owner & ~branch_vein
    if np.any(small & ~owner):
        raise RuntimeError(branch_name + '根归因结果越过所有权边界')
    print_count(branch_name + '根归因后小血管', small)
    return {
        'small': small.astype(np.uint8),
        'vein_removed': vein_removed.astype(np.uint8),
        'isolated_removed': isolated_removed.astype(np.uint8),
        'hole_additions': hole_additions.astype(np.uint8),
        'bridge_additions': bridge_additions.astype(np.uint8),
    }


def process_case(case_name, dicom_dir):
    """按原15步处理单个病例。

    参数
    ----
    case_name:
        病例文件夹名称，例如 ``1002``。
    dicom_dir:
        该病例的DICOM目录。目录内部可以继续包含子目录，原DICOM读取函数
        会递归发现序列并选择切片数量最多的序列。
    """
    filename = case_name + '.nii.gz'
    name = case_name
    output_folder = os.path.join(OUTPUT_DIR, name)
    os.makedirs(output_folder, exist_ok=True)
    final_path = os.path.join(
        output_folder,
        name + '_complete_artery_small_vessels_no_large_veins_final.nii.gz',
    )
    if os.path.isfile(final_path) and (not OVERWRITE):
        print('[跳过]', filename)
        return final_path
    start_time = time.time()
    print('\n[处理]', case_name, flush=True)
    print('  DICOM输入：', dicom_dir, flush=True)

    ct_image = read_dicom_ct(
        dicom_dir
    )

    if SAVE_DICOM_DIRECT_CT:
        dicom_ct_path = os.path.join(
            output_folder,
            name + '_dicom_direct_ct_hu.nii.gz',
        )

        sitk.WriteImage(
            ct_image,
            dicom_ct_path,
            True,
        )

        print(
            '  已保存DICOM直读CT：',
            dicom_ct_path,
            flush=True,
        )
    ct_array = sitk.GetArrayFromImage(ct_image).astype(np.float32)
    spacing = ct_image.GetSpacing()
    print('  尺寸：', ct_image.GetSize())
    print('  间距：', spacing)
    print('  HU范围：', float(np.nanmin(ct_array)), '到', float(np.nanmax(ct_array)))
    print('  1/15 身体掩码和矩形伪影')
    body, border_artifact = make_body_mask(ct_array, spacing)
    print_count('身体', body)
    print_count('边缘平板伪影', border_artifact)

    print('  2/15 读取和清理骨掩码')
    trunk_path, leg_path = get_bone_paths(filename)
    trunk_bone_raw = load_selected_labels(
        trunk_path,
        ct_image,
        TRUNK_BONE_LABELS,
        '躯干骨掩码',
    ) & body
    leg_bone_raw = load_selected_labels(
        leg_path,
        ct_image,
        LOWER_LEG_BONE_LABELS,
        '小腿骨掩码',
    ) & body
    trunk_bone = clean_bone_mask(trunk_bone_raw, spacing)
    leg_bone = clean_bone_mask(leg_bone_raw, spacing)
    (
        semantic_organ_raw,
        semantic_organ_labels_present,
        semantic_organ_volume_litre,
    ) = load_selected_labels_with_presence(
        trunk_path,
        ct_image,
        SEMANTIC_ORGAN_LABELS,
        '上身语义器官',
    )
    semantic_organ = validate_semantic_organ_mask(
        semantic_organ_raw,
        semantic_organ_labels_present,
        semantic_organ_volume_litre,
        body,
    )
    print('  3/15 五区域划分')
    region_map = make_region_map(body, leg_bone, ct_image)
    print('  4/15 骨掩码全局轻微膨胀 + 分区域安全边界')
    all_bone = trunk_bone | leg_bone
    bone_remove, bone_pre_dilated = dilate_mask_by_region(
        all_bone,
        region_map,
        spacing,
    )
    bone_remove &= body
    bone_pre_dilated &= body
    print_count('骨轻微预膨胀', bone_pre_dilated)
    print_count('骨排除', bone_remove)

    body_voxels = max(
        int(np.count_nonzero(body)),
        1,
    )
    bone_fraction = (
        np.count_nonzero(bone_remove)
        / float(body_voxels)
    )
    print(
        '    骨排除占身体比例：',
        round(bone_fraction * 100.0, 2),
        '%',
    )
    if bone_fraction > 0.18:
        raise RuntimeError(
            '骨排除占身体超过18%，结果仍异常；'
            '请检查骨标签映射和空间对齐。'
        )
    print('  5/15 动静脉分组、大血管实心化和V5.2原始种子支持')
    (
        artery_large_raw,
        vein_large_raw,
        unknown_large_raw,
        pulmonary_support_raw,
        upper_seed,
        chest_all_seed,
    ) = load_large_vessels_and_seeds(filename, ct_image)
    iliac_transition_raw = load_iliac_artery_transition_mask(
        filename,
        ct_image,
    )
    artery_large_raw &= body
    vein_large_raw &= body
    unknown_large_raw &= body
    pulmonary_support_raw &= body
    upper_seed &= body
    chest_all_seed &= body
    iliac_transition_raw &= body

    (
        upper_owner,
        lower_owner,
        upper_lower_overlap,
        upper_lower_split_z,
    ) = make_upper_lower_ownership(
        body,
        iliac_transition_raw,
        ct_image,
    )

    artery_large_solid, artery_large_solid_additions = solidify_large_vessel_mask(
        artery_large_raw,
        spacing,
        mask_name='明确动脉',
    )
    artery_large_solid = artery_large_solid.astype(bool) & body
    artery_large_solid_additions = artery_large_solid_additions.astype(bool) & body

    vein_large_solid, vein_large_solid_additions = solidify_large_vessel_mask(
        vein_large_raw,
        spacing,
        mask_name='已知大静脉',
    )
    vein_large_solid = vein_large_solid.astype(bool) & body
    vein_large_solid_additions = vein_large_solid_additions.astype(bool) & body

    unknown_large_solid, unknown_large_solid_additions = solidify_large_vessel_mask(
        unknown_large_raw,
        spacing,
        mask_name='未分类非静脉大血管',
    )
    unknown_large_solid = unknown_large_solid.astype(bool) & body
    unknown_large_solid_additions = unknown_large_solid_additions.astype(bool) & body

    pulmonary_support_solid, pulmonary_support_additions = solidify_large_vessel_mask(
        pulmonary_support_raw,
        spacing,
        mask_name='肺血管恢复支撑',
    )
    pulmonary_support_solid = pulmonary_support_solid.astype(bool) & body
    pulmonary_support_additions = pulmonary_support_additions.astype(bool) & body

    retained_large_solid = artery_large_solid | unknown_large_solid
    all_known_large = retained_large_solid | vein_large_solid | pulmonary_support_solid
    large_remove = gpu_binary_dilation_exact(
        all_known_large,
        ellipsoid(LARGE_VESSEL_REMOVE_MM, spacing),
        operation_name='large_vessel_remove',
    )
    # 初始筛选严格复现V5.2召回：general和chest仍使用原版全部大血管支持。
    # 最终是否属于动脉由后面的独立种子归因决定，而不是由这里直接决定。
    general_seed_shell = make_seed_shell(all_known_large, spacing, SEED_SHELL_INNER_MM, GENERAL_SEED_OUTER_MM)
    chest_seed_shell = make_seed_shell(chest_all_seed, spacing, SEED_SHELL_INNER_MM, CHEST_SEED_OUTER_MM)
    upper_seed_shell = make_seed_shell(upper_seed, spacing, SEED_SHELL_INNER_MM, UPPER_SEED_OUTER_MM)
    valid_seed_area = body & ~bone_remove & ~large_remove
    general_seed_shell &= valid_seed_area
    chest_seed_shell &= valid_seed_area & (region_map == REGION_CHEST)
    upper_seed_shell &= valid_seed_area & (region_map == REGION_UPPER_LIMB)
    print_count('胸部种子壳层', chest_seed_shell)
    print_count('上肢种子壳层', upper_seed_shell)
    print('  6/15 多尺度管状/片状Hessian响应')
    raw_response, raw_plate_response, best_sigma = calculate_frangi(
        ct_array,
        body,
        ct_image,
    )
    print('    病例级自适应：动脉增强、区域背景、Frangi响应和左右下肢')
    side_map = make_left_right_map(body)
    runtime_params, side_overrides, adaptive_report = (
        calibrate_intensity_and_response(
            ct_array,
            raw_response,
            region_map,
            side_map,
            body,
            bone_remove,
            all_known_large,
            artery_large_solid,
        )
    )
    adaptive_report['case_name'] = name
    print('  7/15 局部对比度和组织边缘梯度')
    contrast = calculate_local_contrast(ct_array, body, spacing)
    runtime_params = calibrate_contrast(
        runtime_params,
        adaptive_report,
        contrast,
        region_map,
        body,
        artery_large_solid,
    )
    try:
        validate_runtime_parameters(runtime_params, side_overrides)
    except ValueError as error:
        print('  [自适应回退] 前半段参数检查失败：', str(error))
        runtime_params = deepcopy(REGION_PARAMS)
        side_overrides = {}
        adaptive_report['fallback_to_v5_2'] = True
        adaptive_report['fallback_reason'] = '前半段参数检查失败：' + str(error)
    gradient_magnitude, gradient_weight = calculate_gradient_weight(
        ct_array,
        body,
        region_map,
        spacing,
        runtime_params,
    )
    print('  8/15 构造有效区域')
    min_hu_map = parameter_map(
        region_map,
        'min_hu',
        runtime_params,
        side_map,
        side_overrides,
    )
    valid_mask = body & ~border_artifact & ~bone_remove & ~large_remove & (ct_array >= min_hu_map) & (ct_array <= MAX_CANDIDATE_HU)
    for region_id, params in runtime_params.items():
        print_count(params['name'] + '有效区', valid_mask & (region_map == region_id))
    if not np.any(valid_mask):
        raise RuntimeError('有效候选区域为空，请检查掩码空间')
    print('  9/15 分区域归一化、片状抑制和评分')
    normalized_response = normalize_response_by_region(
        raw_response,
        valid_mask,
        region_map,
        'vessel',
        runtime_params,
    )
    normalized_plate_response = normalize_response_by_region(
        raw_plate_response,
        valid_mask,
        region_map,
        'plate',
        runtime_params,
    )
    tubularity_weight = normalized_response / (
        normalized_response
        + PLATE_SUPPRESSION_WEIGHT * normalized_plate_response
        + 1e-6
    )
    tubularity_weight[~valid_mask] = 0.0
    print_count(
        '通过管状-片状判别',
        valid_mask & (tubularity_weight >= MIN_TUBULARITY_WEIGHT),
    )
    score = calculate_score(
        ct_array,
        normalized_response,
        contrast,
        tubularity_weight,
        gradient_weight,
        valid_mask,
        region_map,
        runtime_params,
        side_map,
        side_overrides,
    )
    print('    score最大值：', float(np.max(score)))
    (
        runtime_params,
        side_overrides,
        adaptive_bridge_radii,
        adaptive_seed_link_mm,
    ) = calibrate_score_thresholds(
        runtime_params,
        side_overrides,
        adaptive_report,
        score,
        valid_mask,
        region_map,
        side_map,
    )
    try:
        validate_runtime_parameters(runtime_params, side_overrides)
    except ValueError as error:
        print('  [自适应回退] score参数检查失败，仅阈值后半段回退：', str(error))
        for region_id, base_params in REGION_PARAMS.items():
            for key in (
                'weak',
                'strong',
                'min_volume',
                'min_length',
                'min_linearity',
                'min_mean_score',
                'min_max_score',
            ):
                runtime_params[region_id][key] = base_params[key]
        for override in side_overrides.values():
            override.pop('weak', None)
            override.pop('strong', None)
        adaptive_bridge_radii = dict(GAP_BRIDGE_MM_BY_REGION)
        adaptive_seed_link_mm = FINAL_SEED_LINK_MM
        adaptive_report['threshold_fallback_reason'] = str(error)
    print('    自适应最终参数摘要：')
    for region_id, params in runtime_params.items():
        print(
            '      ',
            params['name'],
            'HU=', round(params['min_hu'], 2), '/', round(params['full_hu'], 2),
            'weak/strong=', round(params['weak'], 5), '/', round(params['strong'], 5),
            'bridge=', round(adaptive_bridge_radii[region_id], 2), 'mm',
        )
    for side_key in sorted(side_overrides):
        override = side_overrides[side_key]
        if 'weak' in override:
            print(
                '      side',
                side_key,
                'HU=', round(override.get('min_hu', runtime_params[int(side_key.split(':')[0])]['min_hu']), 2),
                'weak/strong=', round(override['weak'], 5), '/', round(override['strong'], 5),
            )
    adaptive_parameter_path = os.path.join(
        output_folder,
        name + '_adaptive_parameters.json',
    )
    save_adaptive_report(adaptive_report, adaptive_parameter_path)
    print('  10/15 强弱双阈值')
    weak, strong = make_hysteresis_masks(
        score,
        valid_mask,
        region_map,
        spacing,
        runtime_params,
        side_map,
        side_overrides,
    )
    print_count('弱候选', weak)
    print_count('强候选', strong)
    fill_support = valid_mask & (tubularity_weight >= MIN_TUBULARITY_WEIGHT)

    print('  11/15 上身支路独立执行原筛选、补洞、桥接和根归因')
    upper_branch = _run_small_vessel_branch(
        '上身',
        upper_owner,
        weak,
        strong,
        score,
        region_map,
        general_seed_shell,
        chest_seed_shell,
        upper_seed_shell,
        fill_support,
        artery_large_solid,
        vein_large_solid,
        unknown_large_solid,
        pulmonary_support_solid,
        spacing,
        runtime_params,
        adaptive_bridge_radii,
        adaptive_seed_link_mm,
    )

    print('  12/15 下身支路独立执行附件原腿部逻辑')
    lower_branch = _run_small_vessel_branch(
        '下身',
        lower_owner,
        weak,
        strong,
        score,
        region_map,
        general_seed_shell,
        chest_seed_shell,
        upper_seed_shell,
        fill_support,
        artery_large_solid,
        vein_large_solid,
        unknown_large_solid,
        pulmonary_support_solid,
        spacing,
        runtime_params,
        adaptive_bridge_radii,
        adaptive_seed_link_mm,
    )
    lower_recall_report = validate_lower_branch_recall(
        lower_branch['small'],
        lower_owner,
        region_map,
        side_map,
    )

    print('  13/15 仅清理上身语义器官边缘，再融合上下身小血管')
    (
        upper_small_cleaned,
        upper_organ_removed,
        upper_organ_zone,
    ) = suppress_upper_organ_edges(
        upper_branch['small'],
        semantic_organ,
        upper_owner,
        artery_large_solid,
        ct_array,
        tubularity_weight,
        score,
        region_map,
        spacing,
        runtime_params,
    )
    small_vessel_final = merge_independent_branches(
        upper_small_cleaned,
        lower_branch['small'],
        upper_owner,
        lower_owner,
    )
    small_vessel_final = (
        small_vessel_final.astype(bool) & ~vein_large_solid
    ).astype(np.uint8)
    lower_lost_after_merge = int(np.count_nonzero(
        lower_branch['small'].astype(bool)
        & ~small_vessel_final.astype(bool)
    ))
    if lower_lost_after_merge != 0:
        raise RuntimeError('上下身融合或静脉排除导致下身原逻辑体素丢失')
    print('    下身支路融合丢失体素：0')
    print_count('上下身融合后小血管', small_vessel_final)

    print('  14/15 上下身分别合并大动脉并受约束修补')
    weak_candidate_count = int(np.count_nonzero(weak))
    strong_candidate_count = int(np.count_nonzero(strong))
    upper_small_before_organ_count = int(
        np.count_nonzero(upper_branch['small'])
    )
    upper_organ_removed_count = int(
        np.count_nonzero(upper_organ_removed)
    )
    lower_small_count = int(
        np.count_nonzero(lower_branch['small'])
    )
    overlap_voxel_count = int(
        np.count_nonzero(upper_lower_overlap)
    )

    # 后续报告只需要被删体素的数量，不需要继续持有上下支路各自的
    # 8幅全尺寸uint8质控数组。
    total_vein_removed_count = count_mask_union_voxels(
        vein_large_solid,
        upper_branch['vein_removed'],
        lower_branch['vein_removed'],
    )
    isolated_removed_count = count_mask_union_voxels(
        upper_branch['isolated_removed'],
        lower_branch['isolated_removed'],
    )
    for branch in (upper_branch, lower_branch):
        branch.pop('vein_removed', None)
        branch.pop('isolated_removed', None)
        branch.pop('hole_additions', None)
        branch.pop('bridge_additions', None)

    # 分步原位构造支持区，避免一个长布尔表达式同时保留多份临时数组。
    network_support_base = body.copy()
    network_support_base &= ~border_artifact
    network_support_base &= ~bone_remove
    network_support_base &= ~vein_large_solid
    hu_floor = np.maximum(25.0, min_hu_map * 0.55)
    network_support_base &= ct_array >= hu_floor
    network_support_base &= ct_array <= MAX_CANDIDATE_HU
    del hu_floor

    upper_before_repair = (
        upper_small_cleaned.astype(bool)
        | (retained_large_solid & upper_owner)
    )
    lower_before_repair = (
        lower_branch['small'].astype(bool)
        | (retained_large_solid & lower_owner)
    )

    # 第14步不再需要评分、Hessian、梯度、种子及各支路删除质控。
    # 在进入形态学修补前显式释放，避免依赖Python稍后的垃圾回收时机。
    del (
        trunk_bone_raw,
        leg_bone_raw,
        trunk_bone,
        leg_bone,
        semantic_organ_raw,
        semantic_organ,
        all_bone,
        bone_pre_dilated,
        artery_large_raw,
        vein_large_raw,
        unknown_large_raw,
        pulmonary_support_raw,
        upper_seed,
        chest_all_seed,
        iliac_transition_raw,
        artery_large_solid_additions,
        vein_large_solid_additions,
        unknown_large_solid_additions,
        pulmonary_support_additions,
        artery_large_solid,
        unknown_large_solid,
        pulmonary_support_solid,
        all_known_large,
        large_remove,
        general_seed_shell,
        chest_seed_shell,
        upper_seed_shell,
        valid_seed_area,
        raw_response,
        raw_plate_response,
        best_sigma,
        side_map,
        contrast,
        gradient_magnitude,
        gradient_weight,
        min_hu_map,
        valid_mask,
        normalized_response,
        normalized_plate_response,
        tubularity_weight,
        score,
        weak,
        strong,
        fill_support,
        body,
        region_map,
        border_artifact,
        bone_remove,
        ct_array,
    )
    gc.collect()
    _memory_status('第14步修补前')

    upper_network_support = network_support_base.copy()
    upper_network_support &= upper_owner
    upper_network_support &= ~upper_organ_zone
    upper_complete, upper_network_additions = repair_complete_vessel_network(
        upper_before_repair,
        upper_network_support,
        spacing,
    )
    del (
        upper_before_repair,
        upper_network_additions,
        upper_network_support,
        upper_organ_zone,
    )
    gc.collect()
    _memory_status('上身修补后')

    network_support_base &= lower_owner
    lower_complete, lower_network_additions = repair_complete_vessel_network(
        lower_before_repair,
        network_support_base,
        spacing,
    )
    del lower_before_repair, lower_network_additions, network_support_base
    gc.collect()
    _memory_status('下身修补后')
    upper_complete = (
        (
            upper_complete.astype(bool)
            & upper_owner
            & ~vein_large_solid
        )
        | (retained_large_solid & upper_owner)
    )
    lower_complete = (
        (
            lower_complete.astype(bool)
            & lower_owner
            & ~vein_large_solid
        )
        | (retained_large_solid & lower_owner)
    )
    whole_vessel_final = merge_independent_branches(
        upper_complete,
        lower_complete,
        upper_owner,
        lower_owner,
    )
    whole_vessel_final = (
        (whole_vessel_final.astype(bool) & ~vein_large_solid)
        | retained_large_solid
    ).astype(np.uint8)
    print_count('最终完整血管结果', whole_vessel_final)

    print('  15/15 保存双支路质控和最终结果')
    if not MINIMAL_OUTPUTS:
        save_array(
            upper_small_cleaned.astype(np.uint8),
            ct_image,
            os.path.join(
                output_folder,
                name + '_01_upper_small_vessels_organ_cleaned.nii.gz',
            ),
            sitk.sitkUInt8,
        )
        save_array(
            lower_branch['small'].astype(np.uint8),
            ct_image,
            os.path.join(
                output_folder,
                name + '_02_lower_small_vessels_original_logic.nii.gz',
            ),
            sitk.sitkUInt8,
        )
        save_array(
            upper_organ_removed.astype(np.uint8),
            ct_image,
            os.path.join(
                output_folder,
                name + '_03_upper_organ_edges_removed.nii.gz',
            ),
            sitk.sitkUInt8,
        )
        save_array(
            upper_lower_overlap.astype(np.uint8),
            ct_image,
            os.path.join(
                output_folder,
                name + '_04_iliac_overlap_qc.nii.gz',
            ),
            sitk.sitkUInt8,
        )
        save_array(
            small_vessel_final.astype(np.uint8),
            ct_image,
            os.path.join(
                output_folder,
                name + '_05_small_vessels_upper_lower_merged.nii.gz',
            ),
            sitk.sitkUInt8,
        )
    save_array(whole_vessel_final, ct_image, final_path, sitk.sitkUInt8)
    adaptive_report['output_voxels'] = {
        'weak_candidates': weak_candidate_count,
        'strong_candidates': strong_candidate_count,
        'upper_small_vessels_before_organ_cleaning': (
            upper_small_before_organ_count
        ),
        'upper_organ_edges_removed': upper_organ_removed_count,
        'lower_small_vessels_original_logic': lower_small_count,
        'small_vessels_cleaned': int(np.count_nonzero(small_vessel_final)),
        'complete_vessel': int(np.count_nonzero(whole_vessel_final)),
        'isolated_removed': isolated_removed_count,
        'vein_removed': total_vein_removed_count,
    }
    adaptive_report['upper_lower_split'] = {
        'split_physical_z_mm': float(upper_lower_split_z),
        'overlap_voxels': overlap_voxel_count,
        'lower_branch_recall': lower_recall_report,
        'reads_existing_outputs': False,
    }
    adaptive_report['elapsed_seconds'] = float(time.time() - start_time)
    save_adaptive_report(adaptive_report, adaptive_parameter_path)
    print('[完成]', name)
    print('  总用时：', round(time.time() - start_time, 2), '秒')
    return final_path
