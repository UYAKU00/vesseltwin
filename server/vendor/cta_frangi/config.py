# -*- coding: utf-8 -*-
"""路径、GPU参数、区域阈值和全部算法常量。只需主要修改本文件。"""
import os

ROOT_DIR = os.getenv(
    'VESSELTWIN_DATA_CT_ROOT',
    '/mnt/sda/yuyue/project/data/segmentation-input',
)

# DICOM_ROOT下每个病例使用一个文件夹，例如：
#   chaoyang_all/1002/
#   chaoyang_all/1003/
# 程序会自动遍历病例目录，并明确跳过output文件夹。
DICOM_ROOT = os.getenv(
    'VESSELTWIN_DICOM_ROOT',
    r'/mnt/sda/yuyue/project/data/segmentation-input/dicom',
)

# None表示处理DICOM_ROOT下发现的全部病例。
# 如只想处理部分病例，可改为：CASE_NAMES = ('1002', '1003')
_case_names_raw = os.getenv('VESSELTWIN_CASE_NAMES', '').strip()
CASE_NAMES = (
    tuple(item.strip() for item in _case_names_raw.split(',') if item.strip())
    if _case_names_raw
    else None
)
DICOM_SERIES_UID = os.getenv('VESSELTWIN_DICOM_SERIES_UID') or None

# 原代码所需的多标签骨分割仍按病例放置：
#   seg/1002/1002.nii
#   seg/1002/1002_xiaotui.nii
#   seg/1003/1003.nii
#   seg/1003/1003_xiaotui.nii
# masks.get_bone_paths() 会优先查找病例子目录，并兼容旧的seg根目录格式。
SEG_DIR = os.getenv('VESSELTWIN_SEG_DIR', os.path.join(ROOT_DIR, 'seg'))
OOKI_DIR = os.getenv('VESSELTWIN_OOKI_DIR', os.path.join(ROOT_DIR, 'ooki'))
OUTPUT_DIR = os.getenv(
    'VESSELTWIN_SEGMENTATION_OUTPUT_DIR',
    os.path.join(DICOM_ROOT, 'output_ada_split_recompute_memory_safe'),
)
OVERWRITE = os.getenv('VESSELTWIN_OVERWRITE', 'true').lower() == 'true'
MINIMAL_OUTPUTS = os.getenv(
    'VESSELTWIN_MINIMAL_OUTPUTS',
    'true',
).lower() == 'true'

# 病例级全自适应开关。关闭后完整回退到原 V5.2 固定参数。
ADAPTIVE_ENABLED = True
# 至少需要这么多已知动脉体素，才允许用 ooki 动脉测量增强水平。
ADAPTIVE_MIN_ARTERY_VOXELS = 500
# 自动参数通常只允许在原参数的 0.65～1.35 倍内变化。
ADAPTIVE_PARAMETER_CLAMP = (0.65, 1.35)

# 每个ooki病例目录必须正好包含原代码使用的这16个动静脉掩膜。
EXPECTED_OOKI_FILES = {
    'aorta.nii.gz',
    'brachiocephalic_trunk.nii.gz',
    'brachiocephalic_vein_left.nii.gz',
    'brachiocephalic_vein_right.nii.gz',
    'common_carotid_artery_left.nii.gz',
    'common_carotid_artery_right.nii.gz',
    'iliac_artery_left.nii.gz',
    'iliac_artery_right.nii.gz',
    'iliac_vena_left.nii.gz',
    'iliac_vena_right.nii.gz',
    'inferior_vena_cava.nii.gz',
    'portal_vein_and_splenic_vein.nii.gz',
    'pulmonary_vein.nii.gz',
    'subclavian_artery_left.nii.gz',
    'subclavian_artery_right.nii.gz',
    'superior_vena_cava.nii.gz',
}

# GPU仅替换baseline中原有的binary_dilation实现
GPU_DEVICE_ID = int(os.getenv('VESSELTWIN_GPU_DEVICE_ID', '0'))
GPU_CHUNK_SLICES = int(os.getenv('VESSELTWIN_GPU_CHUNK_SLICES', '96'))
GPU_FREE_CACHE_EACH_CHUNK = False
SAVE_DICOM_DIRECT_CT = False
REGION_UPPER_LIMB = 1
REGION_CHEST = 2
REGION_ABDOMEN_PELVIS = 3
REGION_THIGH = 4
REGION_LOWER_LEG = 5
BODY_THRESHOLD_HU = -500.0
BODY_ERODE_MM = 0.3
BORDER_MARGIN_PIXELS = 3
SLAB_MIN_BBOX_FRACTION = 0.025
SLAB_MIN_FILL_RATIO = 0.35
SLAB_MIN_LONG_AXIS_MM = 160.0
SLAB_MAX_SHORT_AXIS_MM = 110.0
BODY_MIN_COMPONENT_VOLUME_MM3 = 20000.0
BODY_MIN_RELATIVE_SIZE = 0.002
BODY_MAX_COMPONENTS = 12
BONE_CLOSE_MM = 0.8
# 0.9 mm 在本病例中主要向层内扩张约1个体素；随后再追加分体区安全边界。
BONE_PRE_DILATE_MM = 0.9

TRUNK_BONE_LABELS = tuple(
    [25]
    + list(range(26, 51))
    + list(range(69, 79))
    + [91]
    + list(range(92, 118))
)

LOWER_LEG_BONE_LABELS = tuple(range(1, 12))
BONE_DILATE_MM = {
    REGION_UPPER_LIMB: 1.2,
    REGION_CHEST: 1.6,
    REGION_ABDOMEN_PELVIS: 1.5,
    REGION_THIGH: 1.4,
    REGION_LOWER_LEG: 1.4,
}
# 大血管最终会重新合并，因此这里只排除其自身，不再向外挖去0.8 mm壳层。
# 原来的外扩排除会在大小血管交界处制造人为断层和空心边缘。
LARGE_VESSEL_REMOVE_MM = 0.0
SEED_SHELL_INNER_MM = 0.0
LARGE_VESSEL_SOLID_CLOSE_MM = 1.0
LARGE_VESSEL_HOLE_FILL_DISTANCE_MM = 5.0
# 大小血管合并后，只在血管附近2.2 mm内修补被多方向确认的内部孔洞。
FINAL_NETWORK_CLOSE_MM = 0.9
FINAL_NETWORK_HOLE_FILL_DISTANCE_MM = 2.2
# 第14步网络修补只按该Z层数分块工作，避免对完整(约5亿体素)体积
# 同时建立SciPy float64距离图及其工作数组。数值越小峰值内存越低。
FINAL_NETWORK_CHUNK_SLICES = int(
    os.getenv('VESSELTWIN_FINAL_NETWORK_CHUNK_SLICES', '48')
)
# 壳层过宽会把大血管附近的器官边缘误认为“种子相关分支”。
GENERAL_SEED_OUTER_MM = 5.0
CHEST_SEED_OUTER_MM = 6.5
UPPER_SEED_OUTER_MM = 8.0
UPPER_SEED_FILES = {'subclavian_artery_left.nii.gz', 'subclavian_artery_right.nii.gz', 'brachiocephalic_trunk.nii.gz'}
CHEST_SEED_FILES = {
    'aorta.nii.gz',
    'brachiocephalic_trunk.nii.gz',
    'subclavian_artery_left.nii.gz',
    'subclavian_artery_right.nii.gz',
}
# V5.2原始胸部宽松支持集合。它只用于恢复原版召回，最终不会直接决定动脉归属。
CHEST_ALL_SEED_FILES = CHEST_SEED_FILES | {
    'brachiocephalic_vein_left.nii.gz',
    'brachiocephalic_vein_right.nii.gz',
    'pulmonary_vein.nii.gz',
    'superior_vena_cava.nii.gz',
}
# 静脉必须先于动脉判断，避免 brachiocephalic_vein 因含 trunk/其他词被误归入动脉。
VEIN_FILENAME_KEYWORDS = (
    'vein', 'venous', 'vena', 'cava', 'portal', 'sinus',
    'ivc', 'svc', 'jugular', 'azygos', 'hemiazygos',
)
# 肺静脉文件在V5.2中承担了肺部血管恢复支撑。它不作为系统静脉硬删除根，
# 也不会把其大血管掩膜并入Complete；只允许与它相连的肺部细血管候选保留。
PULMONARY_SUPPORT_FILENAME_KEYWORDS = (
    'pulmonary_vein', 'pulmonary_vessel',
)
ARTERY_FILENAME_KEYWORDS = (
    'artery', 'arterial', 'aorta', 'trunk', 'carotid', 'subclavian',
    'axillary', 'brachial', 'radial', 'ulnar', 'iliac', 'femoral',
    'popliteal', 'tibial', 'peroneal', 'fibular', 'celiac',
    'mesenteric', 'coronary',
)
LOWER_LEG_MARGIN_MM = 20.0
THIGH_END_FRACTION = 0.3
ABDOMEN_END_FRACTION = 0.62
UPPER_LIMB_LATERAL_FRACTION = 0.22
WINDOW_MIN_HU = -100.0
WINDOW_MAX_HU = 700.0
MAX_CANDIDATE_HU = 700.0
FRANGI_SIGMAS_MM = (0.7, 0.9, 1.1, 1.4, 1.7, 2.0)
FRANGI_ALPHA = 0.5
FRANGI_BETA = 0.5
FRANGI_GAMMA = 0.5
# 同时计算3D片状响应。器官包膜、骨皮质边缘通常更像“片”，血管更像“管”。
PLATE_SUPPRESSION_WEIGHT = 0.75
# 只排除几乎完全由片状响应主导的体素；其余区域采用软权重，不再硬删。
MIN_TUBULARITY_WEIGHT = 0.10
# 器官/骨边界常伴随强梯度；血管中心相对更平坦。这里只软抑制，不直接删除。
GRADIENT_SIGMA_MM = 0.8
GRADIENT_WEIGHT_FLOOR = 0.72
LOCAL_BACKGROUND_SIGMA_MM = 4.0
REGION_PARAMS = {
    REGION_UPPER_LIMB: {
        'name': 'upper_limb', 'min_hu': 50.0, 'full_hu': 140.0,
        'contrast_start': -1.0, 'contrast_span': 19.0,
        'response_percentile': 99.6, 'weak': 0.012, 'strong': 0.042,
        'gap_mm': 0.7, 'min_volume': 1.0, 'min_length': 3.5,
        'min_linearity': 1.25, 'max_sheet_ratio': 14.0,
        'min_mean_score': 0.014, 'min_max_score': 0.038,
    },
    REGION_CHEST: {
        'name': 'chest', 'min_hu': 50.0, 'full_hu': 145.0,
        'contrast_start': -1.0, 'contrast_span': 20.0,
        'response_percentile': 99.6, 'weak': 0.011, 'strong': 0.038,
        'gap_mm': 0.7, 'min_volume': 0.9, 'min_length': 3.0,
        'min_linearity': 1.20, 'max_sheet_ratio': 14.0,
        'min_mean_score': 0.013, 'min_max_score': 0.034,
    },
    REGION_ABDOMEN_PELVIS: {
        'name': 'abdomen_pelvis', 'min_hu': 90.0, 'full_hu': 205.0,
        'contrast_start': 3.0, 'contrast_span': 28.0,
        'response_percentile': 99.8, 'weak': 0.028, 'strong': 0.085,
        'gap_mm': 0.5, 'min_volume': 5.0, 'min_length': 8.0,
        'min_linearity': 1.40, 'max_sheet_ratio': 11.0,
        'min_mean_score': 0.032, 'min_max_score': 0.075,
    },
    REGION_THIGH: {
        'name': 'thigh', 'min_hu': 70.0, 'full_hu': 170.0,
        'contrast_start': 1.0, 'contrast_span': 24.0,
        'response_percentile': 99.7, 'weak': 0.019, 'strong': 0.060,
        'gap_mm': 0.6, 'min_volume': 2.5, 'min_length': 6.0,
        'min_linearity': 1.30, 'max_sheet_ratio': 11.0,
        'min_mean_score': 0.023, 'min_max_score': 0.055,
    },
    REGION_LOWER_LEG: {
        'name': 'lower_leg', 'min_hu': 50.0, 'full_hu': 135.0,
        'contrast_start': -1.0, 'contrast_span': 20.0,
        'response_percentile': 99.65, 'weak': 0.014, 'strong': 0.046,
        'gap_mm': 0.7, 'min_volume': 1.5, 'min_length': 4.5,
        'min_linearity': 1.25, 'max_sheet_ratio': 11.0,
        'min_mean_score': 0.017, 'min_max_score': 0.042,
    },
}
# 各体区弱候选占有效区的允许范围。候选过密时自动收紧，过少时自动放宽。
# 这是密度安全阀，不是按病例手工参数。
ADAPTIVE_CANDIDATE_FRACTION = {
    REGION_UPPER_LIMB: (0.0005, 0.040),
    REGION_CHEST: (0.0005, 0.040),
    REGION_ABDOMEN_PELVIS: (0.0003, 0.022),
    REGION_THIGH: (0.0004, 0.025),
    REGION_LOWER_LEG: (0.0005, 0.035),
}
UPPER_SEEDED_MIN_VOLUME_MM3 = 0.6
UPPER_SEEDED_MIN_LENGTH_MM = 1.5
UPPER_SEEDED_MIN_MEAN_SCORE = 0.009
CHEST_SEEDED_MIN_VOLUME_MM3 = 0.6
CHEST_SEEDED_MIN_LENGTH_MM = 1.5
CHEST_SEEDED_MIN_MEAN_SCORE = 0.008
GENERAL_SEEDED_MIN_VOLUME_MM3 = 1.0
GENERAL_SEEDED_MIN_LENGTH_MM = 2.0
GENERAL_SEEDED_MIN_MEAN_SCORE = 0.011
STRONG_COMPONENT_FACTOR = 0.65
# 不再用“长度超过20 mm”直接放行；长的器官边界正是主要假阳性来源。
MAX_COMPONENTS = 1000
RELAXED_FACTOR = 0.72
RELAXED_MIN_LINEARITY = 1.08
SEEDED_MAX_SHEET_RATIO = 18.0
# 先实际桥接小间隙，再进行根归因。最终不允许孤立分量进入结果。
FINAL_SEED_LINK_MM = 1.2
GAP_BRIDGE_MM_BY_REGION = {
    REGION_UPPER_LIMB: 1.2,
    REGION_CHEST: 1.2,
    REGION_ABDOMEN_PELVIS: 1.2,
    REGION_THIGH: 1.8,
    REGION_LOWER_LEG: 1.8,
}
HOLE_FILL_PADDING_MM = 3.0
HOLE_FILL_DIRECT_MIN_AXES = 2
HOLE_FILL_ONE_AXIS_SCORE_FACTOR = 0.35
SOLID_CLOSE_MM = 0.5
HOLE_FILL_DISTANCE_MM = {REGION_UPPER_LIMB: 1.8, REGION_CHEST: 2.0, REGION_ABDOMEN_PELVIS: 1.6, REGION_THIGH: 1.5, REGION_LOWER_LEG: 1.5}

# ---------------------------------------------------------------------------
# 上、下身独立重算
# ---------------------------------------------------------------------------
# 分界由双侧髂动脉的最高物理位置自动确定。下身支路向上多包含一段，
# 使髂动脉根完整落入下身；两条支路在分界附近重叠并最终取并集。
UPPER_LOWER_SPLIT_SUPERIOR_TO_ILIAC_MM = 12.0
UPPER_LOWER_OVERLAP_MM = 30.0

# 下身支路不执行任何新器官抑制，并完整沿用本压缩包原有的
# weak/strong、strict|relaxed、补洞、桥接和根归因逻辑。下面的阈值只做
# “腿几乎为空时拒绝保存”的质量控制，不参与分割。
LOWER_BRANCH_MIN_TOTAL_VOXELS = 3000
LOWER_BRANCH_MIN_LOWER_LEG_VOXELS = 500
LOWER_BRANCH_MIN_EACH_SIDE_VOXELS = 100

# TotalSegmentator total 1～117 多标签图中的腹盆器官。当前病例预检已确认
# 至少双肾标签与CT对齐；不存在的标签会自动忽略。
SEMANTIC_ORGAN_LABELS = (
    1,   # spleen
    2,   # kidney_right
    3,   # kidney_left
    4,   # gallbladder
    5,   # liver
    6,   # stomach
    7,   # pancreas
    8,   # adrenal_gland_right
    9,   # adrenal_gland_left
    18,  # small_bowel
    19,  # duodenum
    20,  # colon
    21,  # urinary_bladder
    22,  # prostate
    23,  # kidney_cyst_left
    24,  # kidney_cyst_right
)
SEMANTIC_ORGAN_MIN_PRESENT_LABELS = 1
SEMANTIC_ORGAN_MIN_VOLUME_LITRE = 0.05
SEMANTIC_ORGAN_MAX_BODY_FRACTION = 0.45

# 只在上身支路内抑制器官及其2 mm边缘。明确ooki动脉附近和同时满足
# 高HU、高分数、高管状性的候选受保护。
UPPER_ORGAN_EDGE_MARGIN_MM = 2.0
UPPER_ORGAN_ARTERY_PROTECT_MM = 4.0
UPPER_ORGAN_TRUSTED_TUBULARITY_MIN = 0.50
UPPER_ORGAN_TRUSTED_SCORE_FACTOR = 0.90
UPPER_ORGAN_TRUSTED_INTENSITY_FRACTION = 0.62
UPPER_ORGAN_TRUSTED_MIN_HU = 120.0
UPPER_ORGAN_MAX_REMOVAL_FRACTION = 0.55
