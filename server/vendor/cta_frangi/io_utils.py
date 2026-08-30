# -*- coding: utf-8 -*-
"""DICOM/NIfTI读取、保存与空间对齐。"""
import os
import numpy as np
import SimpleITK as sitk

from .config import DICOM_SERIES_UID


def discover_dicom_series(dicom_dir):
    candidates = []
    seen = set()

    for root, _, _ in os.walk(dicom_dir):
        try:
            series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(root)
        except Exception:
            series_ids = None

        if not series_ids:
            continue

        for uid in series_ids:
            try:
                files = list(
                    sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
                        root,
                        uid,
                    )
                )
            except Exception:
                continue

            if not files:
                continue

            key = (
                str(uid),
                os.path.abspath(files[0]),
            )

            if key in seen:
                continue

            seen.add(key)

            candidates.append(
                {
                    'uid': str(uid),
                    'folder': root,
                    'files': files,
                }
            )

    if not candidates:
        raise FileNotFoundError(
            'DICOM目录中没有发现可读取序列：'
            + dicom_dir
        )

    return candidates

def read_dicom_ct(dicom_dir):
    candidates = discover_dicom_series(
        dicom_dir
    )

    print('  发现DICOM序列：', flush=True)

    for item in sorted(
        candidates,
        key=lambda value: len(value['files']),
        reverse=True,
    ):
        print(
            '    UID=',
            item['uid'],
            ' 文件数=',
            len(item['files']),
            ' 目录=',
            item['folder'],
            flush=True,
        )

    if DICOM_SERIES_UID is None:
        selected = max(
            candidates,
            key=lambda value: len(value['files']),
        )
    else:
        selected = next(
            (
                item
                for item in candidates
                if item['uid'] == DICOM_SERIES_UID
            ),
            None,
        )

        if selected is None:
            raise RuntimeError(
                '找不到指定DICOM_SERIES_UID：'
                + str(DICOM_SERIES_UID)
            )

    print(
        '  选择DICOM序列：',
        selected['uid'],
        '，切片数：',
        len(selected['files']),
        flush=True,
    )

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(selected['files'])
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()

    image = reader.Execute()

    if image.GetDimension() != 3:
        raise ValueError(
            'DICOM序列读取后不是三维CT'
        )

    return sitk.Cast(
        image,
        sitk.sitkFloat32,
    )

def is_nifti(filename):
    lower = filename.lower()
    return lower.endswith('.nii') or lower.endswith('.nii.gz')

def case_name(filename):
    lower = filename.lower()
    if lower.endswith('.nii.gz'):
        return filename[:-7]
    if lower.endswith('.nii'):
        return filename[:-4]
    return os.path.splitext(filename)[0]

def array_to_image(array, reference, pixel_type):
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    return sitk.Cast(image, pixel_type)

def save_array(array, reference, path, pixel_type):
    sitk.WriteImage(array_to_image(array, reference, pixel_type), path, True)

def same_geometry(image_a, image_b, tolerance=1e-05):
    return image_a.GetSize() == image_b.GetSize() and np.allclose(image_a.GetSpacing(), image_b.GetSpacing(), atol=tolerance) and np.allclose(image_a.GetOrigin(), image_b.GetOrigin(), atol=tolerance) and np.allclose(image_a.GetDirection(), image_b.GetDirection(), atol=tolerance)

def align_mask_to_ct(mask_image, ct_image):
    if same_geometry(mask_image, ct_image):
        return mask_image
    print('  [提示] 掩码与CT空间不同，最近邻重采样到CT空间')
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(ct_image)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(0)
    return resampler.Execute(mask_image)

def load_binary_mask(path, ct_image):
    image = sitk.ReadImage(path)
    if image.GetDimension() != 3:
        raise ValueError('掩码不是三维图像：' + path)
    image = align_mask_to_ct(image, ct_image)
    return sitk.GetArrayFromImage(image) > 0

def load_selected_labels(path, ct_image, selected_labels, mask_name):
    image = sitk.ReadImage(path)

    if image.GetDimension() != 3:
        raise ValueError("多标签掩码不是三维图像：" + path)

    image = align_mask_to_ct(image, ct_image)
    array = sitk.GetArrayFromImage(image)

    present_labels = np.unique(array).astype(np.int32)

    output = np.isin(
        array,
        np.asarray(
            selected_labels,
            dtype=array.dtype,
        ),
    )

    selected_present = [
        int(label)
        for label in selected_labels
        if np.any(present_labels == int(label))
    ]

    volume_litre = (
        np.count_nonzero(output)
        * float(np.prod(ct_image.GetSpacing()))
        / 1_000_000.0
    )

    print(
        "    ",
        mask_name,
        "标签范围：",
        int(present_labels.min()),
        "到",
        int(present_labels.max()),
    )
    print(
        "    ",
        mask_name,
        "保留标签：",
        selected_present,
    )
    print(
        "    ",
        mask_name,
        "骨体素：",
        int(np.count_nonzero(output)),
    )
    print(
        "    ",
        mask_name,
        "骨体积：",
        round(volume_litre, 3),
        "L",
    )

    if not np.any(output):
        raise RuntimeError(mask_name + "按骨标签提取后为空")

    return output


def load_selected_labels_with_presence(
    path,
    ct_image,
    selected_labels,
    mask_name,
):
    """读取多标签掩码，同时返回实际命中的标签和体积。

    与 ``load_selected_labels`` 不同，本函数不把“所选标签为空”解释成骨
    掩码错误，由调用方根据器官标签质量控制决定是否停止。
    """
    image = sitk.ReadImage(path)
    if image.GetDimension() != 3:
        raise ValueError('多标签掩码不是三维图像：' + path)
    image = align_mask_to_ct(image, ct_image)
    array = sitk.GetArrayFromImage(image)
    present_labels = np.unique(array).astype(np.int32)
    selected = np.asarray(selected_labels, dtype=array.dtype)
    output = np.isin(array, selected)
    selected_present = [
        int(label)
        for label in selected_labels
        if np.any(present_labels == int(label))
    ]
    volume_litre = (
        int(np.count_nonzero(output))
        * float(np.prod(ct_image.GetSpacing()))
        / 1_000_000.0
    )
    print(
        '    ',
        mask_name,
        '命中标签：',
        selected_present,
    )
    print(
        '    ',
        mask_name,
        '体素/体积：',
        int(np.count_nonzero(output)),
        '/',
        round(volume_litre, 3),
        'L',
    )
    return output.astype(bool), selected_present, float(volume_litre)
