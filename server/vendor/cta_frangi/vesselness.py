# -*- coding: utf-8 -*-
"""多尺度Frangi/片状响应、局部对比度与候选评分。"""
import numpy as np
import SimpleITK as sitk
from scipy import ndimage

from .config import (
    FRANGI_ALPHA,
    FRANGI_BETA,
    FRANGI_GAMMA,
    FRANGI_SIGMAS_MM,
    GRADIENT_SIGMA_MM,
    GRADIENT_WEIGHT_FLOOR,
    LOCAL_BACKGROUND_SIGMA_MM,
    MIN_TUBULARITY_WEIGHT,
    REGION_PARAMS,
    WINDOW_MAX_HU,
    WINDOW_MIN_HU,
)
from .io_utils import array_to_image
from .masks import ellipsoid


def calculate_frangi(ct_array, body, ct_image):
    windowed = np.clip(ct_array, WINDOW_MIN_HU, WINDOW_MAX_HU)
    windowed = ((windowed - WINDOW_MIN_HU) / (WINDOW_MAX_HU - WINDOW_MIN_HU)).astype(np.float32)
    windowed[~body] = 0.0
    image = array_to_image(windowed, ct_image, sitk.sitkFloat32)
    vessel_objectness = sitk.ObjectnessMeasureImageFilter()
    vessel_objectness.SetObjectDimension(1)
    vessel_objectness.SetBrightObject(True)
    vessel_objectness.SetScaleObjectnessMeasure(True)
    vessel_objectness.SetAlpha(FRANGI_ALPHA)
    vessel_objectness.SetBeta(FRANGI_BETA)
    vessel_objectness.SetGamma(FRANGI_GAMMA)

    plate_objectness = sitk.ObjectnessMeasureImageFilter()
    plate_objectness.SetObjectDimension(2)
    plate_objectness.SetBrightObject(True)
    plate_objectness.SetScaleObjectnessMeasure(True)
    plate_objectness.SetAlpha(FRANGI_ALPHA)
    plate_objectness.SetBeta(FRANGI_BETA)
    plate_objectness.SetGamma(FRANGI_GAMMA)

    maximum_response = np.zeros_like(windowed, dtype=np.float32)
    maximum_plate_response = np.zeros_like(windowed, dtype=np.float32)
    best_sigma = np.zeros_like(windowed, dtype=np.float32)
    for sigma in FRANGI_SIGMAS_MM:
        print('    Frangi sigma =', sigma, 'mm')
        smoothing = sitk.SmoothingRecursiveGaussianImageFilter()
        smoothing.SetSigma(float(sigma))
        smoothed = smoothing.Execute(image)
        response = sitk.GetArrayFromImage(
            vessel_objectness.Execute(smoothed)
        ).astype(np.float32)
        plate_response = sitk.GetArrayFromImage(
            plate_objectness.Execute(smoothed)
        ).astype(np.float32)
        update = response > maximum_response
        maximum_response[update] = response[update]
        best_sigma[update] = float(sigma)
        maximum_plate_response = np.maximum(
            maximum_plate_response,
            plate_response,
        )
    maximum_response[~body] = 0.0
    maximum_plate_response[~body] = 0.0
    best_sigma[~body] = 0.0
    return maximum_response, maximum_plate_response, best_sigma

def calculate_local_contrast(ct_array, body, spacing_xyz):
    sx, sy, sz = map(float, spacing_xyz)
    clipped = np.clip(ct_array, WINDOW_MIN_HU, WINDOW_MAX_HU).astype(np.float32)
    clipped[~body] = WINDOW_MIN_HU
    background = ndimage.gaussian_filter(clipped, sigma=(LOCAL_BACKGROUND_SIGMA_MM / sz, LOCAL_BACKGROUND_SIGMA_MM / sy, LOCAL_BACKGROUND_SIGMA_MM / sx), mode='nearest')
    return clipped - background

def parameter_map(
    region_map,
    key,
    runtime_params=None,
    side_map=None,
    side_overrides=None,
):
    """生成参数图；可叠加病例级参数和左右下肢覆盖值。"""
    params_by_region = REGION_PARAMS if runtime_params is None else runtime_params
    output = np.zeros(region_map.shape, dtype=np.float32)
    for region_id, params in params_by_region.items():
        output[region_map == region_id] = params[key]
    if side_map is not None and side_overrides:
        for composite_key, override in side_overrides.items():
            if key not in override:
                continue
            region_id, side_id = (
                int(value)
                for value in composite_key.split(':', 1)
            )
            output[
                (region_map == region_id)
                & (side_map == side_id)
            ] = float(override[key])
    return output

def normalize_response_by_region(
    response,
    valid_mask,
    region_map,
    response_name,
    runtime_params=None,
):
    params_by_region = REGION_PARAMS if runtime_params is None else runtime_params
    normalized = np.zeros_like(response, dtype=np.float32)
    for region_id, params in params_by_region.items():
        current = valid_mask & (region_map == region_id)
        values = response[current]
        values = values[np.isfinite(values) & (values > 0)]
        if values.size < 50:
            print('    ', params['name'], response_name, '正响应体素过少：', values.size)
            continue
        scale = float(np.percentile(values, params['response_percentile']))
        if not np.isfinite(scale) or scale <= 0:
            scale = float(np.max(values))
        if scale > 0:
            normalized[current] = np.clip(response[current] / (scale + 1e-12), 0.0, 1.0)
        print(
            '    ', params['name'], response_name,
            'scale=', scale,
            'p50=', float(np.percentile(values, 50)),
            'p99=', float(np.percentile(values, 99)),
        )
    return normalized

def calculate_gradient_weight(
    ct_array,
    body,
    region_map,
    spacing_xyz,
    runtime_params=None,
):
    """对强组织边界作软抑制，不用硬阈值切掉细血管。"""
    sx, sy, sz = map(float, spacing_xyz)
    clipped = np.clip(ct_array, WINDOW_MIN_HU, WINDOW_MAX_HU).astype(np.float32)
    gradient = ndimage.gaussian_gradient_magnitude(
        clipped,
        sigma=(
            GRADIENT_SIGMA_MM / sz,
            GRADIENT_SIGMA_MM / sy,
            GRADIENT_SIGMA_MM / sx,
        ),
        mode='nearest',
    ).astype(np.float32)
    gradient[~body] = 0.0

    weight = np.zeros_like(gradient, dtype=np.float32)
    params_by_region = REGION_PARAMS if runtime_params is None else runtime_params
    for region_id, params in params_by_region.items():
        current = body & (region_map == region_id)
        values = gradient[current]
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        scale = float(np.percentile(values, 90))
        scale = max(scale, 1e-6)
        relative = gradient[current] / scale
        center_weight = 1.0 / (1.0 + relative * relative)
        weight[current] = (
            GRADIENT_WEIGHT_FLOOR
            + (1.0 - GRADIENT_WEIGHT_FLOOR) * center_weight
        )
        print('    ', params['name'], 'gradient p90=', scale)
    return gradient, weight

def calculate_score(
    ct_array,
    normalized_response,
    contrast,
    tubularity_weight,
    gradient_weight,
    valid_mask,
    region_map,
    runtime_params=None,
    side_map=None,
    side_overrides=None,
):
    min_hu = parameter_map(
        region_map, 'min_hu', runtime_params, side_map, side_overrides
    )
    full_hu = parameter_map(
        region_map, 'full_hu', runtime_params, side_map, side_overrides
    )
    contrast_start = parameter_map(
        region_map, 'contrast_start', runtime_params, side_map, side_overrides
    )
    contrast_span = parameter_map(
        region_map, 'contrast_span', runtime_params, side_map, side_overrides
    )
    intensity_weight = np.clip((ct_array - min_hu) / (full_hu - min_hu + 1e-08), 0.0, 1.0)
    contrast_weight = np.clip((contrast - contrast_start) / (contrast_span + 1e-08), 0.0, 1.0)
    # V5使用0.20作为下限时，片状判别稍有偏差就会把真实分叉压得很低。
    # Balanced版只把它作为温和软权重，主体仍由Frangi、HU和局部对比度决定。
    shape_weight = 0.55 + 0.45 * tubularity_weight
    score = (
        normalized_response
        * (0.55 + 0.45 * intensity_weight)
        * (0.5 + 0.5 * contrast_weight)
        * shape_weight
        * gradient_weight
    )
    score[~valid_mask] = 0.0
    score[tubularity_weight < MIN_TUBULARITY_WEIGHT] = 0.0
    return np.clip(score, 0.0, 1.0).astype(np.float32)

def make_hysteresis_masks(
    score,
    valid_mask,
    region_map,
    spacing_xyz,
    runtime_params=None,
    side_map=None,
    side_overrides=None,
):
    params_by_region = REGION_PARAMS if runtime_params is None else runtime_params
    weak_map = parameter_map(
        region_map, 'weak', params_by_region, side_map, side_overrides
    )
    strong_map = parameter_map(
        region_map, 'strong', params_by_region, side_map, side_overrides
    )
    weak = valid_mask & (score >= weak_map)
    strong = valid_mask & (score >= strong_map)
    support_limit = weak_map * 0.55
    output = weak.copy()
    for region_id, params in params_by_region.items():
        current_region = region_map == region_id
        current_weak = weak & current_region
        if not np.any(current_weak):
            continue
        closed = ndimage.binary_closing(current_weak, structure=ellipsoid(params['gap_mm'], spacing_xyz))
        support = current_region & valid_mask & (score >= support_limit)
        output |= closed & support
    return (output, strong)
