# -*- coding: utf-8 -*-
"""CuPy GPU初始化与分块三维膨胀。"""
import time
import numpy as np

from .config import (
    GPU_CHUNK_SLICES,
    GPU_DEVICE_ID,
    GPU_FREE_CACHE_EACH_CHUNK,
)

_GPU_BACKEND = None


def initialize_gpu():
    """
    强制使用CuPy GPU。
    GPU不可用时直接停止，不回退CPU。
    """
    try:
        import cupy as cp
        from cupyx.scipy import ndimage as cpx_ndimage
    except Exception as error:
        raise RuntimeError(
            '无法导入CuPy。请安装：'
            'python -m pip install -U "cupy-cuda12x[ctk]"。'
            f'原始错误：{error!r}'
        ) from error

    device_count = int(
        cp.cuda.runtime.getDeviceCount()
    )

    if (
        GPU_DEVICE_ID < 0
        or GPU_DEVICE_ID >= device_count
    ):
        raise RuntimeError(
            f'GPU_DEVICE_ID={GPU_DEVICE_ID}无效，'
            f'当前检测到{device_count}张GPU。'
        )

    cp.cuda.Device(GPU_DEVICE_ID).use()

    # 真正编译并运行kernel，防止仅能识别GPU但缺少CUDA头文件
    try:
        test = cp.zeros(
            (3, 3, 3),
            dtype=cp.bool_,
        )
        test[1, 1, 1] = True

        test_structure = cp.ones(
            (3, 3, 3),
            dtype=cp.bool_,
        )

        test_result = cpx_ndimage.binary_dilation(
            test,
            structure=test_structure,
        )

        cp.cuda.Stream.null.synchronize()

        if int(cp.asnumpy(test_result).sum()) != 27:
            raise RuntimeError(
                'GPU binary_dilation自检结果不为27'
            )

        del test
        del test_structure
        del test_result

    except Exception as error:
        raise RuntimeError(
            'CuPy已安装，但CUDA kernel无法运行。'
            '请执行：python -m pip install -U '
            '"cupy-cuda12x[ctk]"。'
            f'原始错误：{error!r}'
        ) from error

    properties = cp.cuda.runtime.getDeviceProperties(
        GPU_DEVICE_ID
    )

    gpu_name = properties.get(
        'name',
        b'unknown',
    )

    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode(
            'utf-8',
            errors='ignore',
        )

    free_bytes, total_bytes = (
        cp.cuda.runtime.memGetInfo()
    )

    print('GPU初始化成功：', flush=True)
    print(
        f'  GPU {GPU_DEVICE_ID}: {gpu_name}',
        flush=True,
    )
    print(
        '  显存：'
        f'{free_bytes / 1024**3:.2f} GiB空闲 / '
        f'{total_bytes / 1024**3:.2f} GiB总计',
        flush=True,
    )
    print(
        f'  Z方向分块：{GPU_CHUNK_SLICES}层',
        flush=True,
    )

    return cp, cpx_ndimage

def get_gpu_backend():
    global _GPU_BACKEND

    if _GPU_BACKEND is None:
        _GPU_BACKEND = initialize_gpu()

    return _GPU_BACKEND

def gpu_binary_dilation_exact(
    mask,
    structure,
    operation_name='binary_dilation',
):
    """
    与baseline scipy.ndimage.binary_dilation相同的单次3D膨胀。

    使用结构元素Z半径作为halo进行分块，避免块边界截断。
    """
    cp, cpx_ndimage = get_gpu_backend()

    mask = np.asarray(
        mask,
        dtype=bool,
    )

    structure = np.asarray(
        structure,
        dtype=bool,
    )

    if mask.ndim != 3:
        raise ValueError(
            operation_name + '输入mask必须为3D'
        )

    if structure.ndim != 3:
        raise ValueError(
            operation_name + '结构元素必须为3D'
        )

    if not np.any(mask):
        print(
            f'    {operation_name}：输入为空，跳过',
            flush=True,
        )
        return np.zeros_like(
            mask,
            dtype=bool,
        )

    z_count = mask.shape[0]
    chunk_slices = max(
        1,
        int(GPU_CHUNK_SLICES),
    )
    z_radius = structure.shape[0] // 2
    block_count = int(
        np.ceil(z_count / chunk_slices)
    )

    output = np.zeros_like(
        mask,
        dtype=bool,
    )

    gpu_structure = cp.asarray(
        structure,
        dtype=cp.bool_,
    )

    operation_start = time.time()

    print(
        f'    {operation_name} GPU开始：'
        f'mask={mask.shape}，'
        f'structure={structure.shape}，'
        f'共{block_count}块',
        flush=True,
    )

    for block_index, core_start in enumerate(
        range(0, z_count, chunk_slices),
        start=1,
    ):
        block_start = time.time()

        core_end = min(
            z_count,
            core_start + chunk_slices,
        )

        extended_start = max(
            0,
            core_start - z_radius,
        )

        extended_end = min(
            z_count,
            core_end + z_radius,
        )

        local_cpu = np.ascontiguousarray(
            mask[extended_start:extended_end],
            dtype=bool,
        )

        local_gpu = cp.asarray(
            local_cpu,
            dtype=cp.bool_,
        )

        dilated_gpu = cpx_ndimage.binary_dilation(
            local_gpu,
            structure=gpu_structure,
        )

        cp.cuda.Stream.null.synchronize()

        local_core_start = (
            core_start - extended_start
        )

        local_core_end = (
            local_core_start
            + core_end - core_start
        )

        output[
            core_start:core_end
        ] = cp.asnumpy(
            dilated_gpu[
                local_core_start:local_core_end
            ]
        )

        del local_cpu
        del local_gpu
        del dilated_gpu

        if GPU_FREE_CACHE_EACH_CHUNK:
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()

        print(
            f'      {operation_name} '
            f'{block_index}/{block_count}完成，'
            f'Z={core_start}:{core_end}，'
            f'耗时={time.time() - block_start:.2f}s',
            flush=True,
        )

    cp.cuda.Stream.null.synchronize()
    del gpu_structure

    print(
        f'    {operation_name} GPU总耗时：'
        f'{time.time() - operation_start:.2f}s',
        flush=True,
    )

    return output
