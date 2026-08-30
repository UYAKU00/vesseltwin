# -*- coding: utf-8 -*-
"""病例级自适应参数校准。

本模块只校准 V5.2 已有的参数，不改变 Frangi、连通域、补洞、根归因和
静脉删除的处理顺序。所有参数都受原参数附近的安全边界约束；数据不足时
逐区域回退到原版参数。
"""
from copy import deepcopy
import json
import os

import numpy as np

from .config import (
    ADAPTIVE_CANDIDATE_FRACTION,
    ADAPTIVE_ENABLED,
    ADAPTIVE_MIN_ARTERY_VOXELS,
    ADAPTIVE_PARAMETER_CLAMP,
    GAP_BRIDGE_MM_BY_REGION,
    REGION_LOWER_LEG,
    REGION_PARAMS,
    REGION_THIGH,
)


def _finite_values(array, mask):
    values = np.asarray(array[mask], dtype=np.float32)
    return values[np.isfinite(values)]


def _percentile(values, percentile, default):
    if values.size == 0:
        return float(default)
    value = float(np.percentile(values, percentile))
    return value if np.isfinite(value) else float(default)


def _bounded(value, base, low_factor, high_factor, absolute_low=None, absolute_high=None):
    scaled = (
        float(base) * float(low_factor),
        float(base) * float(high_factor),
    )
    low, high = min(scaled), max(scaled)
    if absolute_low is not None:
        low = max(low, float(absolute_low))
    if absolute_high is not None:
        high = min(high, float(absolute_high))
    return float(np.clip(value, low, high))


def make_left_right_map(body):
    """按每个轴位层身体包围盒中线划分两侧；只用于同例左右相对校准。"""
    body = body.astype(bool)
    side_map = np.zeros(body.shape, dtype=np.uint8)
    x_index = np.arange(body.shape[2], dtype=np.float32)[None, :]
    for z_index in range(body.shape[0]):
        points = np.argwhere(body[z_index])
        if points.size == 0:
            continue
        x_min = int(np.min(points[:, 1]))
        x_max = int(np.max(points[:, 1]))
        center = 0.5 * (x_min + x_max)
        current = body[z_index]
        side_map[z_index][current & (x_index <= center)] = 1
        side_map[z_index][current & (x_index > center)] = 2
    return side_map


def _background_mask(body, bone_remove, all_known_large, ct_array):
    return (
        body.astype(bool)
        & ~bone_remove.astype(bool)
        & ~all_known_large.astype(bool)
        & np.isfinite(ct_array)
        & (ct_array >= -100.0)
        & (ct_array <= 500.0)
    )


def calibrate_intensity_and_response(
    ct_array,
    raw_response,
    region_map,
    side_map,
    body,
    bone_remove,
    all_known_large,
    artery_large_solid,
):
    """根据已知动脉增强、区域背景和 Frangi 尾部分布校准前半段参数。"""
    runtime = deepcopy(REGION_PARAMS)
    side_overrides = {}
    report = {
        'enabled': bool(ADAPTIVE_ENABLED),
        'fallback_to_v5_2': False,
        'fallback_reason': None,
        'artery_reference': {},
        'regions': {},
        'side_overrides': {},
    }
    if not ADAPTIVE_ENABLED:
        report['fallback_to_v5_2'] = True
        report['fallback_reason'] = 'ADAPTIVE_ENABLED=False'
        return runtime, side_overrides, report

    artery_values = _finite_values(
        ct_array,
        artery_large_solid.astype(bool)
        & (ct_array >= -100.0)
        & (ct_array <= 700.0),
    )
    if artery_values.size < ADAPTIVE_MIN_ARTERY_VOXELS:
        report['fallback_to_v5_2'] = True
        report['fallback_reason'] = (
            '已知动脉有效体素不足：'
            + str(int(artery_values.size))
            + ' < '
            + str(int(ADAPTIVE_MIN_ARTERY_VOXELS))
        )
        return runtime, side_overrides, report

    artery_p20 = _percentile(artery_values, 20.0, 120.0)
    artery_p50 = _percentile(artery_values, 50.0, 180.0)
    artery_p80 = _percentile(artery_values, 80.0, 260.0)
    report['artery_reference'] = {
        'voxel_count': int(artery_values.size),
        'p20_hu': artery_p20,
        'p50_hu': artery_p50,
        'p80_hu': artery_p80,
    }

    background = _background_mask(
        body,
        bone_remove,
        all_known_large,
        ct_array,
    )
    clamp_low, clamp_high = ADAPTIVE_PARAMETER_CLAMP

    for region_id, base in REGION_PARAMS.items():
        current = background & (region_map == region_id)
        background_values = _finite_values(ct_array, current)
        response_values = _finite_values(
            raw_response,
            current & (raw_response > 0),
        )
        region_report = {
            'background_voxels': int(background_values.size),
            'response_voxels': int(response_values.size),
            'fallback_fields': [],
        }

        if background_values.size >= 500:
            background_p75 = _percentile(
                background_values,
                75.0,
                base['min_hu'],
            )
            enhancement_span = artery_p50 - background_p75
            region_report['background_p75_hu'] = background_p75
            region_report['artery_background_span_hu'] = enhancement_span
            if enhancement_span >= 30.0:
                proposed_min = background_p75 + 0.12 * enhancement_span
                proposed_full = background_p75 + 0.55 * enhancement_span
                blended_min = 0.68 * proposed_min + 0.32 * base['min_hu']
                blended_full = 0.68 * proposed_full + 0.32 * base['full_hu']
                runtime[region_id]['min_hu'] = _bounded(
                    blended_min,
                    base['min_hu'],
                    clamp_low,
                    clamp_high,
                    25.0,
                    180.0,
                )
                runtime[region_id]['full_hu'] = _bounded(
                    blended_full,
                    base['full_hu'],
                    clamp_low,
                    clamp_high,
                    runtime[region_id]['min_hu'] + 25.0,
                    300.0,
                )
            else:
                region_report['fallback_fields'].extend(['min_hu', 'full_hu'])
        else:
            region_report['fallback_fields'].extend(['min_hu', 'full_hu'])

        if response_values.size >= 500:
            p99 = _percentile(response_values, 99.0, 0.0)
            p999 = _percentile(response_values, 99.9, p99)
            tail_ratio = p999 / max(p99, 1e-12)
            # 尾部很尖锐说明少量真实管状结构突出，略降归一化百分位以恢复弱支；
            # 尾部弥散则略升百分位以抑制成片噪声。
            adjustment = float(np.clip((1.8 - tail_ratio) * 0.12, -0.20, 0.20))
            runtime[region_id]['response_percentile'] = float(
                np.clip(
                    base['response_percentile'] + adjustment,
                    99.35,
                    99.90,
                )
            )
            region_report.update({
                'response_p99': p99,
                'response_p99_9': p999,
                'response_tail_ratio': tail_ratio,
            })
        else:
            region_report['fallback_fields'].append('response_percentile')

        region_report['parameters_after_intensity_calibration'] = {
            key: float(runtime[region_id][key])
            for key in ('min_hu', 'full_hu', 'response_percentile')
        }
        report['regions'][str(region_id)] = region_report

    # 下肢左右两侧只校准 HU 门槛；强弱阈值在 score 生成后再次独立校准。
    for region_id in (REGION_THIGH, REGION_LOWER_LEG):
        for side_id in (1, 2):
            key = str(region_id) + ':' + str(side_id)
            current = (
                background
                & (region_map == region_id)
                & (side_map == side_id)
            )
            values = _finite_values(ct_array, current)
            override = {}
            if values.size >= 300:
                background_p75 = _percentile(
                    values,
                    75.0,
                    runtime[region_id]['min_hu'],
                )
                enhancement_span = artery_p50 - background_p75
                if enhancement_span >= 30.0:
                    proposed_min = background_p75 + 0.12 * enhancement_span
                    proposed_full = background_p75 + 0.55 * enhancement_span
                    override['min_hu'] = _bounded(
                        0.68 * proposed_min + 0.32 * REGION_PARAMS[region_id]['min_hu'],
                        REGION_PARAMS[region_id]['min_hu'],
                        clamp_low,
                        clamp_high,
                        25.0,
                        180.0,
                    )
                    override['full_hu'] = _bounded(
                        0.68 * proposed_full + 0.32 * REGION_PARAMS[region_id]['full_hu'],
                        REGION_PARAMS[region_id]['full_hu'],
                        clamp_low,
                        clamp_high,
                        override['min_hu'] + 25.0,
                        300.0,
                    )
            if override:
                side_overrides[key] = override
                report['side_overrides'][key] = {
                    'background_voxels': int(values.size),
                    **{name: float(value) for name, value in override.items()},
                }

    return runtime, side_overrides, report


def calibrate_contrast(
    runtime,
    report,
    contrast,
    region_map,
    body,
    artery_large_solid,
):
    """用局部对比度在已知动脉与普通组织中的分布校准对比度权重。"""
    if report.get('fallback_to_v5_2'):
        return runtime
    artery_mask = artery_large_solid.astype(bool)
    clamp_low, clamp_high = ADAPTIVE_PARAMETER_CLAMP
    for region_id, base in REGION_PARAMS.items():
        artery_values = _finite_values(
            contrast,
            artery_mask & (region_map == region_id),
        )
        background_values = _finite_values(
            contrast,
            body.astype(bool)
            & ~artery_mask
            & (region_map == region_id),
        )
        if artery_values.size < 100:
            artery_values = _finite_values(contrast, artery_mask)
        if artery_values.size < 100 or background_values.size < 500:
            report['regions'][str(region_id)]['fallback_fields'].extend(
                ['contrast_start', 'contrast_span']
            )
            continue
        background_p65 = _percentile(background_values, 65.0, base['contrast_start'])
        artery_p50 = _percentile(artery_values, 50.0, base['contrast_start'] + base['contrast_span'])
        proposed_start = background_p65
        proposed_span = max(artery_p50 - proposed_start, 5.0)
        runtime[region_id]['contrast_start'] = float(
            np.clip(
                0.60 * proposed_start + 0.40 * base['contrast_start'],
                max(-5.0, base['contrast_start'] - 4.0),
                min(10.0, base['contrast_start'] + 4.0),
            )
        )
        runtime[region_id]['contrast_span'] = _bounded(
            0.60 * proposed_span + 0.40 * base['contrast_span'],
            base['contrast_span'],
            clamp_low,
            clamp_high,
            8.0,
            45.0,
        )
        report['regions'][str(region_id)]['parameters_after_contrast_calibration'] = {
            'contrast_start': float(runtime[region_id]['contrast_start']),
            'contrast_span': float(runtime[region_id]['contrast_span']),
            'background_p65': background_p65,
            'artery_p50': artery_p50,
        }
    return runtime


def _density_controlled_thresholds(values, base_weak, base_strong, limits):
    finite = values[np.isfinite(values)]
    if finite.size < 200:
        return float(base_weak), float(base_strong), {
            'voxel_count': int(finite.size),
            'fallback': True,
        }
    weak_min_fraction, weak_max_fraction = limits
    weak = float(base_weak)
    current_fraction = float(np.mean(finite >= weak))
    if current_fraction > weak_max_fraction:
        weak = max(weak, _percentile(finite, 100.0 * (1.0 - weak_max_fraction), weak))
    elif current_fraction < weak_min_fraction:
        weak = min(weak, _percentile(finite, 100.0 * (1.0 - weak_min_fraction), weak))
    weak = _bounded(weak, base_weak, 0.65, 1.50, 0.003, 0.20)

    strong_target = max(weak_min_fraction * 0.20, min(weak_max_fraction * 0.22, 0.012))
    strong = _percentile(finite, 100.0 * (1.0 - strong_target), base_strong)
    strong = _bounded(strong, base_strong, 0.65, 1.50, weak * 1.35, 0.35)
    return weak, strong, {
        'voxel_count': int(finite.size),
        'base_weak_fraction': current_fraction,
        'final_weak_fraction': float(np.mean(finite >= weak)),
        'final_strong_fraction': float(np.mean(finite >= strong)),
        'fallback': False,
    }


def calibrate_score_thresholds(
    runtime,
    side_overrides,
    report,
    score,
    valid_mask,
    region_map,
    side_map,
):
    """按区域及左右下肢候选密度校准强弱阈值和后续形态学参数。"""
    bridge_radii = dict(GAP_BRIDGE_MM_BY_REGION)
    if report.get('fallback_to_v5_2'):
        for region_id, params in runtime.items():
            report['regions'].setdefault(str(region_id), {})
            report['regions'][str(region_id)]['final_parameters'] = {
                key: float(params[key])
                for key in (
                    'min_hu',
                    'full_hu',
                    'contrast_start',
                    'contrast_span',
                    'response_percentile',
                    'weak',
                    'strong',
                    'min_volume',
                    'min_length',
                    'min_linearity',
                    'min_mean_score',
                    'min_max_score',
                )
            }
        report['bridge_radii_mm'] = {
            str(key): float(value)
            for key, value in bridge_radii.items()
        }
        report['final_seed_link_mm'] = 1.2
        return runtime, side_overrides, bridge_radii, 1.2

    threshold_scales = []
    for region_id, base in REGION_PARAMS.items():
        values = score[valid_mask & (region_map == region_id)]
        weak, strong, density = _density_controlled_thresholds(
            values,
            base['weak'],
            base['strong'],
            ADAPTIVE_CANDIDATE_FRACTION[region_id],
        )
        runtime[region_id]['weak'] = weak
        runtime[region_id]['strong'] = strong
        scale = float(np.clip(weak / max(base['weak'], 1e-8), 0.70, 1.40))
        threshold_scales.append(scale)

        # 分数门槛随 score 阈值同向变化；体积、长度和线性只做温和变化。
        runtime[region_id]['min_mean_score'] = float(base['min_mean_score'] * scale)
        runtime[region_id]['min_max_score'] = float(base['min_max_score'] * scale)
        shape_scale = float(np.clip(0.88 + 0.12 * scale, 0.94, 1.08))
        runtime[region_id]['min_volume'] = float(base['min_volume'] * shape_scale)
        runtime[region_id]['min_length'] = float(base['min_length'] * shape_scale)
        runtime[region_id]['min_linearity'] = float(
            base['min_linearity'] * np.clip(0.94 + 0.06 * scale, 0.96, 1.05)
        )
        bridge_radii[region_id] = float(
            np.clip(
                GAP_BRIDGE_MM_BY_REGION[region_id] * (1.08 if scale < 0.90 else 0.92 if scale > 1.20 else 1.0),
                0.9,
                2.2,
            )
        )
        report['regions'][str(region_id)]['score_density'] = density
        report['regions'][str(region_id)]['final_parameters'] = {
            key: float(runtime[region_id][key])
            for key in (
                'min_hu',
                'full_hu',
                'contrast_start',
                'contrast_span',
                'response_percentile',
                'weak',
                'strong',
                'min_volume',
                'min_length',
                'min_linearity',
                'min_mean_score',
                'min_max_score',
            )
        }

    # 左右腿独立密度控制，随后限制两侧阈值比，防止一侧因伪影被极端收紧。
    for region_id in (REGION_THIGH, REGION_LOWER_LEG):
        side_thresholds = {}
        for side_id in (1, 2):
            key = str(region_id) + ':' + str(side_id)
            values = score[
                valid_mask
                & (region_map == region_id)
                & (side_map == side_id)
            ]
            weak, strong, density = _density_controlled_thresholds(
                values,
                REGION_PARAMS[region_id]['weak'],
                REGION_PARAMS[region_id]['strong'],
                ADAPTIVE_CANDIDATE_FRACTION[region_id],
            )
            side_thresholds[side_id] = [weak, strong]
            side_overrides.setdefault(key, {})
            side_overrides[key].update({'weak': weak, 'strong': strong})
            report['side_overrides'].setdefault(key, {})
            report['side_overrides'][key]['score_density'] = density

        weak_values = [side_thresholds[side][0] for side in (1, 2)]
        weak_center = float(np.sqrt(max(weak_values[0], 1e-8) * max(weak_values[1], 1e-8)))
        for side_id in (1, 2):
            key = str(region_id) + ':' + str(side_id)
            bounded_weak = float(np.clip(side_thresholds[side_id][0], weak_center / 1.25, weak_center * 1.25))
            bounded_strong = max(side_thresholds[side_id][1], bounded_weak * 1.35)
            side_overrides[key]['weak'] = bounded_weak
            side_overrides[key]['strong'] = bounded_strong
            report['side_overrides'][key].update({
                'weak': bounded_weak,
                'strong': bounded_strong,
            })

    lower_scale = float(np.median([
        runtime[REGION_THIGH]['weak'] / REGION_PARAMS[REGION_THIGH]['weak'],
        runtime[REGION_LOWER_LEG]['weak'] / REGION_PARAMS[REGION_LOWER_LEG]['weak'],
    ]))
    final_seed_link_mm = float(np.clip(1.2 * (1.08 if lower_scale < 0.9 else 0.92 if lower_scale > 1.2 else 1.0), 1.0, 1.5))
    report['bridge_radii_mm'] = {
        str(key): float(value)
        for key, value in bridge_radii.items()
    }
    report['final_seed_link_mm'] = final_seed_link_mm
    report['threshold_scale_median'] = float(np.median(threshold_scales))
    return runtime, side_overrides, bridge_radii, final_seed_link_mm


def validate_runtime_parameters(runtime, side_overrides):
    """检查所有自动参数的有限性和必要顺序；失败时由调用方整体回退。"""
    for region_id, params in runtime.items():
        required = (
            'min_hu',
            'full_hu',
            'contrast_span',
            'response_percentile',
            'weak',
            'strong',
        )
        if not all(np.isfinite(float(params[key])) for key in required):
            raise ValueError('区域' + str(region_id) + '存在非有限自适应参数')
        if not params['min_hu'] < params['full_hu']:
            raise ValueError('区域' + str(region_id) + '不满足 min_hu < full_hu')
        if not 0.0 < params['weak'] < params['strong'] <= 1.0:
            raise ValueError('区域' + str(region_id) + '不满足 0 < weak < strong <= 1')
    for key, values in side_overrides.items():
        if 'min_hu' in values and not values['min_hu'] < values['full_hu']:
            raise ValueError('侧别' + key + '不满足 min_hu < full_hu')
        if 'weak' in values and not 0.0 < values['weak'] < values['strong'] <= 1.0:
            raise ValueError('侧别' + key + '不满足 0 < weak < strong <= 1')


def save_adaptive_report(report, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temporary_path = output_path + '.tmp'
    with open(temporary_path, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write('\n')
    os.replace(temporary_path, output_path)
