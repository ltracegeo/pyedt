import logging
import math
import numpy as np
import time

from .functions import (
    INF,
    INF_U32,
    INF_F32,
    _cpu_2d_pass_y_u32,
    _cpu_2d_pass_x_u32,
    _cpu_2d_pass_x_multilabel_u32,
    _cpu_2d_pass_y_f32,
    _cpu_2d_pass_x_f32,
    _cpu_2d_pass_x_multilabel_f32,
    _cpu_3d_pass_zy_u32,
    _cpu_3d_pass_z_u32,
    _cpu_3d_pass_y_u32,
    _cpu_3d_pass_x_u32,
    _cpu_3d_pass_y_multilabel_u32,
    _cpu_3d_pass_x_multilabel_u32,
    _cpu_3d_pass_zy_f32,
    _cpu_3d_pass_z_f32,
    _cpu_3d_pass_y_f32,
    _cpu_3d_pass_x_f32,
    _cpu_3d_pass_y_multilabel_f32,
    _cpu_3d_pass_x_multilabel_f32,
    _cpu_3d_serial_f32,
    single_pass_erosion,
    single_pass_erosion_serial,
    single_pass_erosion_multilabel,
    gpu_pass1_x_u32,
    gpu_pass1_x_f32,
    gpu_pass1_x_multilabel_u32,
    gpu_pass1_x_multilabel_f32,
    gpu_pass_y_u32,
    gpu_pass_z_u32,
    gpu_pass_y_multilabel_u32,
    gpu_pass_z_multilabel_u32,
    gpu_pass_y_f32,
    gpu_pass_z_f32,
    gpu_pass_y_multilabel_f32,
    gpu_pass_z_multilabel_f32,
    gpu_inplace_sqrt_u32,
    gpu_inplace_sqrt_f32,
    inplace_sqrt,
    inplace_sqrt_float32_serial,
    as_contiguous,
)
from numba import cuda, float32, uint16, uint32, njit, prange, set_num_threads, get_num_threads

logger = logging.getLogger("numba")
logger.setLevel(logging.ERROR)

BASE_DEVICE_MEMORY_USE = 5000000
BYTES_PER_PIXEL = 4
MEMORY_TOLERANCE_MARGIN = 1.1
MIN_SIZE_FOR_GPU = 1000000000

_GPU_MAX_WORKERS = 32768
_GPU_THREADS_PER_BLOCK = 128


def _normalize_scale(scale, ndim):
    """Normalize ``scale`` to a 3-tuple of floats and compute an optional overflow-guard multiplier.

    ``scale`` may be ``False``/``None`` (no scale), a single number (same spacing
    on every axis), or a sequence of 1 to 3 numbers in array axis order.
    Returns ``(None, 1.0)`` when no scale is given.
    """
    if scale is None or scale is False:
        return None, 1.0
    usage = "scale must be False, a positive number, or a sequence of 1 to 3 positive numbers"
    if isinstance(scale, (bool, np.bool_)):
        raise TypeError(f"{usage}, got {scale!r}")
    values = (scale,) if np.ndim(scale) == 0 else tuple(scale)
    if not 1 <= len(values) <= 3:
        raise ValueError(f"{usage}, got {len(values)} values")
    try:
        values = tuple(float(v) for v in values)
    except (TypeError, ValueError):
        raise TypeError(f"{usage}, got {scale!r}") from None
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError(f"{usage}, got {scale!r}")

    if len(values) == 1:
        s = values * 3
    elif len(values) == 2:
        s = (values[0], values[1], 1.0)
    else:
        s = values

    active = s[:2] if ndim == 2 else s
    max_s = max(active)
    min_s = min(active)
    mul = 1.0
    if max_s > 1e14 or min_s < 1e-14:
        mul = 1.0 / max_s
        s = (s[0] * mul, s[1] * mul, s[2] * mul)
    return s, mul


def _gpu_launch_config(num_lines):
    threads = _GPU_THREADS_PER_BLOCK
    max_workers = min(((num_lines + threads - 1) // threads) * threads, _GPU_MAX_WORKERS)
    if max_workers < threads:
        max_workers = threads
    blocks = max_workers // threads
    return blocks, threads, max_workers


def edt_gpu(A, closed_border=False, sqrt_result=True, scale=False, multilabel=False):
    """Euclidean distance transform on the GPU, sending the whole image at once.

    Takes the same arguments as :func:`edt` (without ``force_method``,
    ``minimum_segments`` and ``buffer``) and returns the same result. Needs a
    CUDA GPU with room for the input, a 4-byte output and a small workspace;
    for larger images use :func:`edt_gpu_split`.
    """
    input_2d = (A.ndim == 2)
    A_contig = np.ascontiguousarray(A)
    if input_2d:
        A_3d = A_contig.reshape(A_contig.shape[0], A_contig.shape[1], 1)
    else:
        A_3d = A_contig

    w, h, d = A_3d.shape
    s, mul = _normalize_scale(scale, 2 if input_2d else 3)
    use_f32 = s is not None

    A_d = cuda.to_device(A_3d)
    if use_f32:
        B_d = cuda.device_array((w, h, d), dtype=np.float32)
    else:
        if (not multilabel) and (A_3d.dtype == np.uint32):
            B_d = A_d
        else:
            B_d = cuda.device_array((w, h, d), dtype=np.uint32)

    # Pass 1: Axis X (coalesced linear scan, 0 workspace)
    if d == 1:
        bx, by = 1, 128
    else:
        bx, by = 32, 8
    gx = (d + bx - 1) // bx
    gy = (h + by - 1) // by

    if use_f32:
        if multilabel:
            gpu_pass1_x_multilabel_f32[(gx, gy), (bx, by)](A_d, B_d, closed_border, np.float64(s[0]))
        else:
            gpu_pass1_x_f32[(gx, gy), (bx, by)](A_d, B_d, closed_border, np.float64(s[0]))
    else:
        if multilabel:
            gpu_pass1_x_multilabel_u32[(gx, gy), (bx, by)](A_d, B_d, closed_border)
        else:
            gpu_pass1_x_u32[(gx, gy), (bx, by)](A_d, B_d, closed_border)

    if (not multilabel) and (B_d is not A_d):
        del A_d

    # Workspace for Pass 2 (Y) and Pass 3 (Z)
    do_y = h > 1
    do_z = d > 1
    fused_sqrt_y = sqrt_result and do_y and (not do_z) and (mul == 1.0)
    fused_sqrt_z = sqrt_result and do_z and (mul == 1.0)

    if do_y or do_z:
        max_len = max(h if do_y else 1, d if do_z else 1)
        num_lines = max(w * d if do_y else 1, w * h if do_z else 1)
        blocks, threads, max_workers = _gpu_launch_config(num_lines)
        v_ws = cuda.device_array((max_len + 2, max_workers), dtype=np.int32)
        if use_f32:
            g_ws = cuda.device_array((max_len + 2, max_workers), dtype=np.float64)
            f_ws = cuda.device_array((max_len + 2, max_workers), dtype=np.float32)
        else:
            g_ws = cuda.device_array((max_len + 2, max_workers), dtype=np.int64)

        if do_y:
            by_blocks, by_threads, _ = _gpu_launch_config(w * d)
            if use_f32:
                if multilabel:
                    gpu_pass_y_multilabel_f32[by_blocks, by_threads](
                        B_d, A_d, v_ws, g_ws, f_ws, closed_border, np.float64(s[1]), fused_sqrt_y
                    )
                else:
                    gpu_pass_y_f32[by_blocks, by_threads](
                        B_d, v_ws, g_ws, f_ws, closed_border, np.float64(s[1]), fused_sqrt_y
                    )
            else:
                if multilabel:
                    gpu_pass_y_multilabel_u32[by_blocks, by_threads](
                        B_d, A_d, v_ws, g_ws, closed_border, fused_sqrt_y
                    )
                else:
                    gpu_pass_y_u32[by_blocks, by_threads](
                        B_d, v_ws, g_ws, closed_border, fused_sqrt_y
                    )

        if do_z:
            bz_blocks, bz_threads, _ = _gpu_launch_config(w * h)
            if use_f32:
                if multilabel:
                    gpu_pass_z_multilabel_f32[bz_blocks, bz_threads](
                        B_d, A_d, v_ws, g_ws, f_ws, closed_border, np.float64(s[2]), fused_sqrt_z
                    )
                else:
                    gpu_pass_z_f32[bz_blocks, bz_threads](
                        B_d, v_ws, g_ws, f_ws, closed_border, np.float64(s[2]), fused_sqrt_z
                    )
            else:
                if multilabel:
                    gpu_pass_z_multilabel_u32[bz_blocks, bz_threads](
                        B_d, A_d, v_ws, g_ws, closed_border, fused_sqrt_z
                    )
                else:
                    gpu_pass_z_u32[bz_blocks, bz_threads](
                        B_d, v_ws, g_ws, closed_border, fused_sqrt_z
                    )

        del v_ws, g_ws
        if use_f32:
            del f_ws

    sqrt_done = fused_sqrt_y or fused_sqrt_z
    if sqrt_result and (not sqrt_done) and (mul == 1.0):
        total = w * h * d
        threads = 256
        blocks = (total + threads - 1) // threads
        if use_f32:
            gpu_inplace_sqrt_f32[blocks, threads](B_d)
        else:
            gpu_inplace_sqrt_u32[blocks, threads](B_d)
        sqrt_done = True

    B = B_d.copy_to_host()
    del B_d
    if multilabel:
        del A_d

    if mul != 1.0:
        B /= (mul ** 2)
        if sqrt_result and not sqrt_done:
            inplace_sqrt(B)
    if sqrt_result:
        B = B.view(np.float32)

    if input_2d:
        return B[:, :, 0]
    return B


def edt_gpu_split(A, segments, closed_border=False, sqrt_result=True, scale=False, multilabel=False):
    """Euclidean distance transform on the GPU, for images too large for GPU memory.

    Each pass splits the image into ``segments**2`` prisms along the two axes
    it doesn't scan and sends them to the GPU one at a time. ``segments`` is
    the number of splits per axis; the other arguments and the result are the
    same as for :func:`edt`. Usually slower than :func:`edt_cpu` and
    :func:`edt_gpu`, because every pass copies the whole image to the GPU and back.
    """
    input_2d = (A.ndim == 2)
    A_contig = np.ascontiguousarray(A)
    if input_2d:
        A_3d = A_contig.reshape(A_contig.shape[0], A_contig.shape[1], 1)
    else:
        A_3d = A_contig

    w, h, d = A_3d.shape
    s, mul = _normalize_scale(scale, 2 if input_2d else 3)
    use_f32 = s is not None

    B = np.empty((w, h, d), dtype=np.float32 if use_f32 else np.uint32)

    # Pass 1: Axis X split across (y, z)
    seg_y = 1 if h == 1 else segments
    seg_z = 1 if d == 1 else segments
    for i in range(seg_y):
        y0 = i * h // seg_y
        y1 = (i + 1) * h // seg_y
        for j in range(seg_z):
            z0 = j * d // seg_z
            z1 = (j + 1) * d // seg_z
            a_prism = as_contiguous(A_3d[:, y0:y1, z0:z1])
            pw, ph, pd = a_prism.shape
            a_d = cuda.to_device(a_prism)
            if (not use_f32) and (not multilabel) and (a_prism.dtype == np.uint32):
                b_d = a_d
            else:
                b_d = cuda.device_array((pw, ph, pd), dtype=B.dtype)
            bx, by = (1, 128) if pd == 1 else (32, 8)
            gx = (pd + bx - 1) // bx
            gy = (ph + by - 1) // by
            if use_f32:
                if multilabel:
                    gpu_pass1_x_multilabel_f32[(gx, gy), (bx, by)](a_d, b_d, closed_border, np.float64(s[0]))
                else:
                    gpu_pass1_x_f32[(gx, gy), (bx, by)](a_d, b_d, closed_border, np.float64(s[0]))
            else:
                if multilabel:
                    gpu_pass1_x_multilabel_u32[(gx, gy), (bx, by)](a_d, b_d, closed_border)
                else:
                    gpu_pass1_x_u32[(gx, gy), (bx, by)](a_d, b_d, closed_border)
            b_prism = b_d.copy_to_host()
            B[:, y0:y1, z0:z1] = b_prism
            same_buf = (b_d is a_d)
            del a_d
            if not same_buf:
                del b_d

    do_y = h > 1
    do_z = d > 1
    fused_sqrt_y = sqrt_result and do_y and (not do_z) and (mul == 1.0)
    fused_sqrt_z = sqrt_result and do_z and (mul == 1.0)

    # Pass 2: Axis Y split across (x, z)
    if do_y:
        seg_x = 1 if w == 1 else segments
        seg_z = 1 if d == 1 else segments
        for i in range(seg_x):
            x0 = i * w // seg_x
            x1 = (i + 1) * w // seg_x
            for j in range(seg_z):
                z0 = j * d // seg_z
                z1 = (j + 1) * d // seg_z
                b_prism = as_contiguous(B[x0:x1, :, z0:z1])
                pw, ph, pd = b_prism.shape
                b_d = cuda.to_device(b_prism)
                blocks, threads, max_workers = _gpu_launch_config(pw * pd)
                v_ws = cuda.device_array((ph + 2, max_workers), dtype=np.int32)
                if use_f32:
                    g_ws = cuda.device_array((ph + 2, max_workers), dtype=np.float64)
                    f_ws = cuda.device_array((ph + 2, max_workers), dtype=np.float32)
                else:
                    g_ws = cuda.device_array((ph + 2, max_workers), dtype=np.int64)
                if multilabel:
                    r_prism = as_contiguous(A_3d[x0:x1, :, z0:z1])
                    r_d = cuda.to_device(r_prism)
                    if use_f32:
                        gpu_pass_y_multilabel_f32[blocks, threads](
                            b_d, r_d, v_ws, g_ws, f_ws, closed_border, np.float64(s[1]), fused_sqrt_y
                        )
                    else:
                        gpu_pass_y_multilabel_u32[blocks, threads](
                            b_d, r_d, v_ws, g_ws, closed_border, fused_sqrt_y
                        )
                    del r_d
                else:
                    if use_f32:
                        gpu_pass_y_f32[blocks, threads](
                            b_d, v_ws, g_ws, f_ws, closed_border, np.float64(s[1]), fused_sqrt_y
                        )
                    else:
                        gpu_pass_y_u32[blocks, threads](
                            b_d, v_ws, g_ws, closed_border, fused_sqrt_y
                        )
                b_d.copy_to_host(b_prism)
                B[x0:x1, :, z0:z1] = b_prism
                del b_d, v_ws, g_ws
                if use_f32:
                    del f_ws

    # Pass 3: Axis Z split across (x, y)
    if do_z:
        seg_x = 1 if w == 1 else segments
        seg_y = 1 if h == 1 else segments
        for i in range(seg_x):
            x0 = i * w // seg_x
            x1 = (i + 1) * w // seg_x
            for j in range(seg_y):
                y0 = j * h // seg_y
                y1 = (j + 1) * h // seg_y
                b_prism = as_contiguous(B[x0:x1, y0:y1, :])
                pw, ph, pd = b_prism.shape
                b_d = cuda.to_device(b_prism)
                blocks, threads, max_workers = _gpu_launch_config(pw * ph)
                v_ws = cuda.device_array((pd + 2, max_workers), dtype=np.int32)
                if use_f32:
                    g_ws = cuda.device_array((pd + 2, max_workers), dtype=np.float64)
                    f_ws = cuda.device_array((pd + 2, max_workers), dtype=np.float32)
                else:
                    g_ws = cuda.device_array((pd + 2, max_workers), dtype=np.int64)
                if multilabel:
                    r_prism = as_contiguous(A_3d[x0:x1, y0:y1, :])
                    r_d = cuda.to_device(r_prism)
                    if use_f32:
                        gpu_pass_z_multilabel_f32[blocks, threads](
                            b_d, r_d, v_ws, g_ws, f_ws, closed_border, np.float64(s[2]), fused_sqrt_z
                        )
                    else:
                        gpu_pass_z_multilabel_u32[blocks, threads](
                            b_d, r_d, v_ws, g_ws, closed_border, fused_sqrt_z
                        )
                    del r_d
                else:
                    if use_f32:
                        gpu_pass_z_f32[blocks, threads](
                            b_d, v_ws, g_ws, f_ws, closed_border, np.float64(s[2]), fused_sqrt_z
                        )
                    else:
                        gpu_pass_z_u32[blocks, threads](
                            b_d, v_ws, g_ws, closed_border, fused_sqrt_z
                        )
                b_d.copy_to_host(b_prism)
                B[x0:x1, y0:y1, :] = b_prism
                del b_d, v_ws, g_ws
                if use_f32:
                    del f_ws

    sqrt_done = fused_sqrt_y or fused_sqrt_z
    if mul != 1.0:
        B /= (mul ** 2)
    if sqrt_result and not sqrt_done:
        inplace_sqrt(B)
    if sqrt_result:
        B = B.view(np.float32)

    if input_2d:
        return B[:, :, 0]
    return B


def edt_cpu(A, closed_border=False, sqrt_result=True, limit_cpus=None, scale=False, multilabel=False, buffer=None):
    """Euclidean distance transform on the CPU, using all of numba's threads.

    Takes the same arguments as :func:`edt` (without ``force_method`` and
    ``minimum_segments``) and returns the same result.

    Parameters
    ----------
    limit_cpus : int, optional
        If given, sets numba's thread count to this value before running. This
        is numba's process-wide setting, so it also applies to later calls.
    """
    if limit_cpus:
        set_num_threads(limit_cpus)
    nt = get_num_threads()

    input_2d = (A.ndim == 2)
    s, mul = _normalize_scale(scale, 2 if input_2d else 3)
    use_f32 = s is not None

    if buffer is not None and (buffer.shape != A.shape or buffer.dtype.itemsize != 4):
        raise ValueError(
            f"buffer must have the input's shape {A.shape} and a 4-byte dtype such as float32 or uint32, "
            f"got shape {buffer.shape} and dtype {buffer.dtype}"
        )
    B = buffer
    if use_f32:
        if B is None:
            B = np.empty(A.shape, dtype=np.float32)
        else:
            B = B.view(np.float32)
    else:
        if B is None:
            B = np.empty(A.shape, dtype=np.uint32)
        else:
            B = B.view(np.uint32)

    if input_2d:
        w, h = A.shape
        fused_sqrt_x = sqrt_result and (w > 1) and (mul == 1.0)
        if use_f32:
            _cpu_2d_pass_y_f32(A, B, closed_border, s[1], multilabel)
            if w > 1:
                if multilabel:
                    _cpu_2d_pass_x_multilabel_f32(B, A, closed_border, s[0], fused_sqrt_x, nt)
                else:
                    _cpu_2d_pass_x_f32(B, closed_border, s[0], fused_sqrt_x, nt)
        else:
            _cpu_2d_pass_y_u32(A, B, closed_border, multilabel)
            if w > 1:
                if multilabel:
                    _cpu_2d_pass_x_multilabel_u32(B, A, closed_border, fused_sqrt_x, nt)
                else:
                    _cpu_2d_pass_x_u32(B, closed_border, fused_sqrt_x, nt)

        if mul != 1.0:
            B /= (mul ** 2)
        if sqrt_result and not fused_sqrt_x:
            inplace_sqrt(B[..., np.newaxis])
        if sqrt_result:
            B = B.view(np.float32)
        return B

    # 3D path
    w, h, d = A.shape
    if d == 1:
        # Effectively 2D stored as (w, h, 1)
        A2 = A[:, :, 0]
        B2 = B[:, :, 0]
        fused_sqrt_x = sqrt_result and (w > 1) and (mul == 1.0)
        if use_f32:
            _cpu_2d_pass_y_f32(A2, B2, closed_border, s[1], multilabel)
            if w > 1:
                if multilabel:
                    _cpu_2d_pass_x_multilabel_f32(B2, A2, closed_border, s[0], fused_sqrt_x, nt)
                else:
                    _cpu_2d_pass_x_f32(B2, closed_border, s[0], fused_sqrt_x, nt)
        else:
            _cpu_2d_pass_y_u32(A2, B2, closed_border, multilabel)
            if w > 1:
                if multilabel:
                    _cpu_2d_pass_x_multilabel_u32(B2, A2, closed_border, fused_sqrt_x, nt)
                else:
                    _cpu_2d_pass_x_u32(B2, closed_border, fused_sqrt_x, nt)
        if mul != 1.0:
            B /= (mul ** 2)
        if sqrt_result and not fused_sqrt_x:
            inplace_sqrt(B)
        if sqrt_result:
            B = B.view(np.float32)
        return B

    fused_sqrt_x = sqrt_result and (w > 1) and (mul == 1.0)
    fused_sqrt_y = sqrt_result and (w == 1) and (h > 1) and (mul == 1.0)

    if use_f32:
        if h > 1 and (not multilabel) and w >= nt:
            _cpu_3d_pass_zy_f32(A, B, closed_border, s[2], s[1], fused_sqrt_y, nt)
        else:
            _cpu_3d_pass_z_f32(A, B, closed_border, s[2], multilabel)
            if h > 1:
                if multilabel:
                    _cpu_3d_pass_y_multilabel_f32(B, A, closed_border, s[1], fused_sqrt_y, nt)
                else:
                    _cpu_3d_pass_y_f32(B, closed_border, s[1], fused_sqrt_y, nt)
        if w > 1:
            if multilabel:
                _cpu_3d_pass_x_multilabel_f32(B, A, closed_border, s[0], fused_sqrt_x, nt)
            else:
                _cpu_3d_pass_x_f32(B, closed_border, s[0], fused_sqrt_x, nt)
    else:
        if h > 1 and (not multilabel) and w >= nt:
            _cpu_3d_pass_zy_u32(A, B, closed_border, fused_sqrt_y, nt)
        else:
            _cpu_3d_pass_z_u32(A, B, closed_border, multilabel)
            if h > 1:
                if multilabel:
                    _cpu_3d_pass_y_multilabel_u32(B, A, closed_border, fused_sqrt_y, nt)
                else:
                    _cpu_3d_pass_y_u32(B, closed_border, fused_sqrt_y, nt)
        if w > 1:
            if multilabel:
                _cpu_3d_pass_x_multilabel_u32(B, A, closed_border, fused_sqrt_x, nt)
            else:
                _cpu_3d_pass_x_u32(B, closed_border, fused_sqrt_x, nt)

    if mul != 1.0:
        B /= (mul ** 2)
    if sqrt_result and not (fused_sqrt_x or fused_sqrt_y):
        inplace_sqrt(B)
    if sqrt_result:
        B = B.view(np.float32)
    return B


def edt_cpu_in_disk(
    input_path,
    output_path,
    closed_border=False,
    limit_cpus=None,
    scale=False,
    sqrt_result=False,
    n_splits=2,
):
    """Experimental: Euclidean distance transform of a TIFF image too large for RAM.

    Neither the input nor the output is ever held in memory as a whole. The
    input is memory-mapped (directly when its data is stored uncompressed and
    contiguously; otherwise tifffile decodes it into a temporary memory-mapped
    file on disk), and the output is written to a memory-mapped TIFF. Each pass
    processes the image in ``n_splits**2`` prisms, so peak RAM use is about two
    float32 prisms, ``8 * voxels / n_splits**2`` bytes.

    Parameters
    ----------
    input_path : str or path-like
        2D or 3D TIFF image. Non-zero voxels are foreground.
    output_path : str or path-like
        Where to write the result, as a float32 BigTIFF with the input's shape.
    closed_border, scale :
        As for :func:`edt`.
    limit_cpus : int, optional
        As for :func:`edt_cpu`.
    sqrt_result : bool
        If True, write distances; if False (default), write squared distances.
        The output is float32 either way.
    n_splits : int
        Number of splits per axis; raise it to lower peak RAM use.

    ``multilabel`` is not supported.
    """
    import tifffile as tf

    if limit_cpus:
        set_num_threads(limit_cpus)

    with tf.TiffFile(input_path) as tif:
        A_mmap = tif.series[0].asarray(out="memmap")
        try:
            _edt_cpu_in_disk_passes(A_mmap, output_path, closed_border, scale, sqrt_result, n_splits)
        finally:
            _close_memmap(A_mmap)


def _close_memmap(array):
    """Release a numpy memmap's file mapping (on Windows an open mapping keeps the file locked)."""
    mm = getattr(array, "_mmap", None)
    if mm is not None:
        mm.close()


def _edt_cpu_in_disk_passes(A, output_path, closed_border, scale, sqrt_result, n_splits):
    import tifffile as tf

    s, mul = _normalize_scale(scale, A.ndim)
    if s is None:
        s = (False, False, False)

    B_mmap = tf.memmap(
        output_path,
        shape=A.shape,
        dtype=np.float32,
        bigtiff=True,
        photometric="minisblack",
    )
    B = B_mmap

    try:
        input_2d = (B.ndim == 2)
        if input_2d:
            B = B[..., np.newaxis]
            A = A[..., np.newaxis]

        if not input_2d:
            for i in range(n_splits):
                for j in range(n_splits):
                    y_min = i * A.shape[1] // n_splits
                    y_max = (i + 1) * A.shape[1] // n_splits
                    z_min = j * A.shape[2] // n_splits
                    z_max = (j + 1) * A.shape[2] // n_splits
                    prism = np.empty((A.shape[0], y_max - y_min, z_max - z_min), dtype=np.float32)
                    _fill_array(A[:, y_min:y_max, z_min:z_max], prism)
                    single_pass_erosion(prism, closed_border=closed_border, scale=s[0], axis="x")
                    B[:, y_min:y_max, z_min:z_max] = prism
                    B_mmap.flush()
            for i in range(n_splits):
                for j in range(n_splits):
                    x_min = i * A.shape[0] // n_splits
                    x_max = (i + 1) * A.shape[0] // n_splits
                    z_min = j * A.shape[2] // n_splits
                    z_max = (j + 1) * A.shape[2] // n_splits
                    prism = np.array(B[x_min:x_max, :, z_min:z_max])
                    single_pass_erosion(prism, closed_border=closed_border, scale=s[1], axis="y")
                    B[x_min:x_max, :, z_min:z_max] = prism
                    B_mmap.flush()
            for i in range(n_splits):
                for j in range(n_splits):
                    x_min = i * A.shape[0] // n_splits
                    x_max = (i + 1) * A.shape[0] // n_splits
                    y_min = j * A.shape[1] // n_splits
                    y_max = (j + 1) * A.shape[1] // n_splits
                    prism = np.array(B[x_min:x_max, y_min:y_max, :])
                    single_pass_erosion(prism, closed_border=closed_border, scale=s[2], axis="z")
                    if mul != 1.0:
                        prism /= mul ** 2
                    if sqrt_result:
                        inplace_sqrt(prism)
                        prism = prism.view(np.float32)
                    B[x_min:x_max, y_min:y_max, :] = prism
                    B_mmap.flush()
        else:
            for i in range(n_splits):
                y_min = i * A.shape[1] // n_splits
                y_max = (i + 1) * A.shape[1] // n_splits
                prism = np.empty((A.shape[0], y_max - y_min, 1), dtype=np.float32)
                _fill_array(A[:, y_min:y_max, :], prism)
                single_pass_erosion(prism, closed_border=closed_border, scale=s[0], axis="x")
                B[:, y_min:y_max, :] = prism
                B_mmap.flush()
            for i in range(n_splits):
                x_min = i * A.shape[0] // n_splits
                x_max = (i + 1) * A.shape[0] // n_splits
                prism = np.array(B[x_min:x_max, :, :])
                single_pass_erosion(prism, closed_border=closed_border, scale=s[1], axis="y")
                if mul != 1.0:
                    prism /= mul ** 2
                if sqrt_result:
                    inplace_sqrt(prism)
                    prism = prism.view(np.float32)
                B[x_min:x_max, :, :] = prism
                B_mmap.flush()
    finally:
        B_mmap.flush()
        _close_memmap(B_mmap)


@njit
def jit_edt_cpu(
    A,
    closed_border=False,
    sqrt_result=True,
    limit_cpus=0,
    scale=(1.0, 1.0, 1.0),
):
    """Single-threaded :func:`edt_cpu` for 3D images that can be called from numba-compiled code.

    Always returns float32. ``scale`` must be a tuple of three floats.
    """
    if limit_cpus > 0:
        set_num_threads(limit_cpus)
    B = np.empty(A.shape, dtype=np.float32)
    _cpu_3d_serial_f32(A, B, closed_border, scale[0], scale[1], scale[2], sqrt_result)
    return B


@njit(parallel=True)
def _fill_array(A, B):
    if A.ndim == 3:
        w, h, d = A.shape
        for i in prange(w):
            for j in range(h):
                for k in range(d):
                    if A[i, j, k] != 0:
                        B[i, j, k] = np.uint32(INF)
                    else:
                        B[i, j, k] = 0
    else:
        w, h = A.shape
        for i in prange(w):
            for j in range(h):
                if A[i, j] != 0:
                    B[i, j] = np.uint32(INF)
                else:
                    B[i, j] = 0


@njit(parallel=True, cache=True)
def _as_uint32(A):
    B = np.empty(A.shape, dtype=np.uint32)
    if A.ndim == 3:
        w, h, d = A.shape
        for i in prange(w):
            for j in range(h):
                for k in range(d):
                    B[i, j, k] = np.uint32(A[i, j, k])
    else:
        w, h = A.shape
        for i in prange(w):
            for j in range(h):
                B[i, j] = np.uint32(A[i, j])
    return B


@njit(parallel=True, cache=True)
def _as_float32(A):
    B = np.empty(A.shape, dtype=np.float32)
    if A.ndim == 3:
        w, h, d = A.shape
        for i in prange(w):
            for j in range(h):
                for k in range(d):
                    B[i, j, k] = np.float32(A[i, j, k])
    else:
        w, h = A.shape
        for i in prange(w):
            for j in range(h):
                B[i, j] = np.float32(A[i, j])
    return B


def edt(A, force_method=None, minimum_segments=3, closed_border=False, sqrt_result=True, scale=False, multilabel=False, buffer=None):
    """Euclidean distance transform of a 2D or 3D image.

    For each non-zero (foreground) voxel, computes the distance to the nearest
    zero (background) voxel. Background voxels get 0. Any numeric or bool
    dtype is accepted.

    Parameters
    ----------
    A : numpy.ndarray
        2D or 3D image. Non-zero voxels are foreground.
    force_method : {None, "cpu", "gpu", "gpu-split"}
        Implementation to use. None (default) picks "cpu", which was the
        fastest in every benchmark (see the README). "gpu" sends the whole
        image to the GPU; "gpu-split" sends it in pieces, for images that
        don't fit in GPU memory. Both GPU methods need CUDA.
    minimum_segments : int
        "gpu-split" only: minimum number of splits per axis. More are used if
        the pieces wouldn't fit in free GPU memory.
    closed_border : bool
        If True, everything outside the image counts as background, so no
        distance exceeds the distance to the image edge. If False (default),
        the outside is ignored.
    sqrt_result : bool
        If True (default), return distances as float32. If False, return
        squared distances: uint32 without ``scale``, float32 with it.
    scale : False, number or sequence of numbers
        Voxel spacing in array axis order (axis 0, 1[, 2]); a single number
        applies to every axis. Distances are then in the same unit. Default
        False: spacing 1 on every axis.
    multilabel : bool
        If True, the values of ``A`` are labels and each voxel gets the
        distance to the nearest voxel with a different label. Label 0 is
        background as usual.
    buffer : numpy.ndarray, optional
        "cpu" only: preallocated output with the shape of ``A`` and a 4-byte
        dtype (float32 or uint32). It is overwritten, and the result is a
        view of it.

    Returns
    -------
    numpy.ndarray
        Same shape as ``A``; dtype as described for ``sqrt_result``. Voxels
        with no background to measure to (for example when ``A`` has no
        zeros and ``closed_border`` is False) get ``inf`` in float32 output
        and 2147483647 in uint32 output.
    """
    if A.ndim not in (2, 3):
        raise ValueError(f"A must be a 2D or 3D array, got {A.ndim} dimensions")
    if force_method is None:
        method = _auto_decide_method(A)
    elif force_method in ("cpu", "gpu", "gpu-split"):
        method = force_method
    else:
        raise ValueError(f"force_method must be one of 'cpu', 'gpu' or 'gpu-split', was {force_method}")

    if method == "cpu":
        return edt_cpu(
            A,
            closed_border=closed_border,
            sqrt_result=sqrt_result,
            scale=scale,
            multilabel=multilabel,
            buffer=buffer,
        )
    elif method == "gpu":
        return edt_gpu(
            A,
            closed_border=closed_border,
            sqrt_result=sqrt_result,
            scale=scale,
            multilabel=multilabel,
        )
    elif method == "gpu-split":
        free_memory, total_memory = cuda.current_context().get_memory_info()
        expected_memory_use = (A.size * BYTES_PER_PIXEL + BASE_DEVICE_MEMORY_USE) * MEMORY_TOLERANCE_MARGIN
        segments = math.ceil(math.sqrt(expected_memory_use / free_memory))
        if minimum_segments:
            segments = max(segments, minimum_segments)
        return edt_gpu_split(
            A,
            segments,
            closed_border=closed_border,
            sqrt_result=sqrt_result,
            scale=scale,
            multilabel=multilabel,
        )


def run_benchmark(
    size_override=None,
    plot=False,
    test_sqrt=False,
    other_modules_benchmark=True,
    gpu_split_segments=(2, 3, 4),
):
    """Quick timing of pyedt's methods on central-cube images; needs CUDA.

    Also times scipy.ndimage, SimpleITK, edt and cuCIM when installed and
    ``other_modules_benchmark`` is True. Returns ``{"<method>_<size>": seconds}``.
    For the benchmark shown in the README, see ``doc/generate_benchmarks.py``.
    """
    try:
        from scipy import ndimage
    except ModuleNotFoundError as e:
        logging.info("failed to load scipy", e)
        ndimage_loaded = False
    else:
        ndimage_loaded = other_modules_benchmark

    try:
        import SimpleITK as sitk
    except ModuleNotFoundError as e:
        logging.info("failed to load SimpleITK", e)
        sitk_loaded = False
    else:
        sitk_loaded = other_modules_benchmark

    try:
        import edt as edt_ws
    except ModuleNotFoundError as e:
        logging.info("failed to load edt", e)
        edt_loaded = False
    else:
        edt_loaded = other_modules_benchmark

    try:
        import cupy as cp
        from cucim.core.operations import morphology
    except ModuleNotFoundError as e:
        print("failed to load cucim", e)
        cucim_loaded = False
    else:
        cucim_loaded = True

    results = dict()
    size = 20
    A = np.zeros((size, size, size), dtype=np.uint32)
    A[size // 4 : 3 * size // 4, size // 4 : 3 * size // 4, size // 4 : 3 * size // 4] = 1
    _ = edt(A, force_method="cpu")
    _ = edt(A, force_method="gpu")
    _ = edt(A, force_method="gpu-split")

    if size_override:
        sizes = size_override
    else:
        sizes = (200, 500, 1000, 1500, 2000)

    for size in sizes:
        A = np.zeros((size, size, size), dtype=np.uint32)
        A[size // 4 : 3 * size // 4, size // 4 : 3 * size // 4, size // 4 : 3 * size // 4] = 1

        for method in ("cpu", "gpu"):
            try:
                start_time = time.monotonic()
                _ = edt(A, force_method=method, sqrt_result=False)
                end_time = time.monotonic()
            except Exception as e:
                logging.info(method, size, e)
                results[f"{method}_{size}"] = "fail"
            else:
                results[f"{method}_{size}"] = end_time - start_time
            if test_sqrt:
                try:
                    start_time = time.monotonic()
                    _ = edt(A, force_method=method, sqrt_result=True)
                    end_time = time.monotonic()
                except Exception as e:
                    logging.info(method, size, e)
                    results[f"{method}_sqrt_{size}"] = "fail"
                else:
                    results[f"{method}_sqrt_{size}"] = end_time - start_time
        for segments in gpu_split_segments:
            try:
                start_time = time.monotonic()
                _ = edt(A, force_method="gpu-split", minimum_segments=segments, sqrt_result=False)
                end_time = time.monotonic()
            except Exception as e:
                logging.info("gpu-split", size, e)
                results[f"gpu-split_{segments}_{size}"] = "fail"
            else:
                results[f"gpu-split_{segments}_{size}"] = end_time - start_time
            if test_sqrt:
                try:
                    start_time = time.monotonic()
                    _ = edt(A, force_method="gpu-split", minimum_segments=segments, sqrt_result=True)
                    end_time = time.monotonic()
                except Exception as e:
                    logging.info("gpu-split", size, e)
                    results[f"gpu-split_{segments}_sqrt_{size}"] = "fail"
                else:
                    results[f"gpu-split_{segments}_sqrt_{size}"] = end_time - start_time

        if ndimage_loaded:
            try:
                start_time = time.monotonic()
                _ = ndimage.distance_transform_edt(A)
                end_time = time.monotonic()
            except Exception as e:
                logging.info("ndimage", size, e)
                results[f"ndimage_{size}"] = "fail"
            else:
                results[f"ndimage_{size}"] = end_time - start_time

        if sitk_loaded:
            try:
                start_time = time.monotonic()
                _ = sitk.SignedMaurerDistanceMap(sitk.GetImageFromArray(A))
                end_time = time.monotonic()
            except Exception as e:
                logging.info("sitk", size, e)
                results[f"sitk_{size}"] = "fail"
            else:
                results[f"sitk_{size}"] = end_time - start_time

        if edt_loaded:
            try:
                start_time = time.monotonic()
                _ = edt_ws.edt(A)
                end_time = time.monotonic()
            except Exception as e:
                logging.info("edt", size, e)
                results[f"edt_{size}"] = "fail"
            else:
                results[f"edt_{size}"] = end_time - start_time

        if cucim_loaded:
            try:
                start_time = time.monotonic()
                AA = cp.array(A)
                _ = morphology.distance_transform_edt(AA)
                end_time = time.monotonic()
                del AA
                cp._default_memory_pool.free_all_blocks()
            except Exception as e:
                print("cucim", size, e)
                results[f"cucim_{segments}_{size}"] = "fail"
            else:
                results[f"cucim_{segments}_{size}"] = end_time - start_time

    if plot:
        import matplotlib.pyplot as plt

        ax = plt.subplot(111)
        ax.set_yscale("log")
        cpu_names = [i for i in results.keys() if "cpu" in i and "sqrt" not in i]
        cpu_sqrt_names = [i for i in results.keys() if "cpu" in i and "sqrt" in i]
        gpu_names = [i for i in results.keys() if "gpu" in i and "split" not in i and "sqrt" not in i]
        gpu_sqrt_names = [i for i in results.keys() if "gpu" in i and "split" not in i and "sqrt" in i]
        gpu_split_2_names = [i for i in results.keys() if "gpu-split_2" in i and "sqrt" not in i]
        gpu_sqrt_split_2_names = [i for i in results.keys() if "gpu-split_2" in i and "sqrt" in i]
        gpu_split_3_names = [i for i in results.keys() if "gpu-split_3" in i and "sqrt" not in i]
        gpu_sqrt_split_3_names = [i for i in results.keys() if "gpu-split_3" in i and "sqrt" in i]
        gpu_split_4_names = [i for i in results.keys() if "gpu-split_4" in i and "sqrt" not in i]
        gpu_sqrt_split_4_names = [i for i in results.keys() if "gpu-split_4" in i and "sqrt" in i]
        ndimage_names = [i for i in results.keys() if "ndimage" in i]
        sitk_names = [i for i in results.keys() if "sitk" in i]
        edt_names = [i for i in results.keys() if "edt" in i]
        cucim_names = [i for i in results.keys() if "cucim" in i]
        values = [
            cpu_names,
            cpu_sqrt_names,
            gpu_names,
            gpu_sqrt_names,
            gpu_split_2_names,
            gpu_sqrt_split_2_names,
            gpu_split_3_names,
            gpu_sqrt_split_3_names,
            gpu_split_4_names,
            gpu_sqrt_split_4_names,
            ndimage_names,
            sitk_names,
            edt_names,
            cucim_names,
        ]
        values = [i for i in values if len(i) > 0]
        for val in values:
            ax.plot(
                list(int(i.split("_")[-1]) for i in val if results[i] != "fail"),
                list(results[i] for i in val if results[i] != "fail"),
                "o--",
                label=val[0][: val[0].rfind("_")],
            )
        plt.xlabel("Volume edge size")
        plt.ylabel("Run time [s]")
        plt.legend()
        plt.show()

    return results


def _auto_decide_method(A, multilabel=False):
    """Method used by :func:`edt` when ``force_method`` is None.

    Always "cpu": it was faster than "gpu" and "gpu-split" at every size
    benchmarked (on both an RTX 3090 Ti and an RTX 4090, where the GPU methods
    are limited by copying the image to and from the GPU), and it can't fail
    on a missing or misconfigured CUDA setup. Use ``force_method`` to run on
    the GPU.
    """
    return "cpu"


auto_decide_method = _auto_decide_method  # fix for pytest
