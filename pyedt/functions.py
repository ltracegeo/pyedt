import logging
import math
import numpy as np

from numba import cuda, int32, int64, uint32, float32, float64, njit, prange

logger = logging.getLogger("numba")
logger.setLevel(logging.ERROR)

INF = 2**31 - 1
INF_U32 = np.uint32(INF)
INF_F32 = np.float32(np.inf)
INF_F32_BITS = np.uint32(0x7F800000)
MAX_STEPS = 10**6

_CPU_TILE = 16


############################################
### CPU 1D Linear Pass 1 (Binary & Multilabel)
############################################

@njit(cache=True)
def _pass1_line_u32(src, dst, n, closed_border):
    d_val = 0 if closed_border else -1
    for k in range(n):
        if src[k] == 0:
            d_val = 0
            dst[k] = np.uint32(0)
        else:
            if d_val >= 0:
                d_val += 1
                dst[k] = np.uint32(d_val * d_val)
            else:
                dst[k] = INF_U32
    d_val = 0 if closed_border else -1
    for k in range(n - 1, -1, -1):
        if src[k] == 0:
            d_val = 0
        elif d_val >= 0:
            d_val += 1
            sq = np.uint32(d_val * d_val)
            if sq < dst[k]:
                dst[k] = sq


@njit(cache=True)
def _pass1_line_f32(src, dst, n, closed_border, scale):
    s2 = np.float64(scale) * np.float64(scale)
    d_val = 0 if closed_border else -1
    for k in range(n):
        if src[k] == 0:
            d_val = 0
            dst[k] = np.float32(0.0)
        else:
            if d_val >= 0:
                d_val += 1
                dst[k] = np.float32(s2 * (np.float64(d_val) * np.float64(d_val)))
            else:
                dst[k] = INF_F32
    d_val = 0 if closed_border else -1
    for k in range(n - 1, -1, -1):
        if src[k] == 0:
            d_val = 0
        elif d_val >= 0:
            d_val += 1
            sq = np.float32(s2 * (np.float64(d_val) * np.float64(d_val)))
            if sq < dst[k]:
                dst[k] = sq


@njit(cache=True)
def _pass1_line_multilabel_u32(src, dst, n, closed_border):
    if n == 0:
        return
    prev = 0 if closed_border else src[0]
    d_val = 0 if closed_border else -1
    for k in range(n):
        lbl = src[k]
        if lbl == 0:
            d_val = 0
            dst[k] = np.uint32(0)
        else:
            if lbl != prev:
                d_val = 1
                dst[k] = np.uint32(1)
            elif d_val >= 0:
                d_val += 1
                dst[k] = np.uint32(d_val * d_val)
            else:
                dst[k] = INF_U32
        prev = lbl

    prev = 0 if closed_border else src[n - 1]
    d_val = 0 if closed_border else -1
    for k in range(n - 1, -1, -1):
        lbl = src[k]
        if lbl == 0:
            d_val = 0
        else:
            if lbl != prev:
                d_val = 1
                if np.uint32(1) < dst[k]:
                    dst[k] = np.uint32(1)
            elif d_val >= 0:
                d_val += 1
                sq = np.uint32(d_val * d_val)
                if sq < dst[k]:
                    dst[k] = sq
        prev = lbl


@njit(cache=True)
def _pass1_line_multilabel_f32(src, dst, n, closed_border, scale):
    if n == 0:
        return
    s2 = np.float64(scale) * np.float64(scale)
    s2_f32 = np.float32(s2)
    prev = 0 if closed_border else src[0]
    d_val = 0 if closed_border else -1
    for k in range(n):
        lbl = src[k]
        if lbl == 0:
            d_val = 0
            dst[k] = np.float32(0.0)
        else:
            if lbl != prev:
                d_val = 1
                dst[k] = s2_f32
            elif d_val >= 0:
                d_val += 1
                dst[k] = np.float32(s2 * (np.float64(d_val) * np.float64(d_val)))
            else:
                dst[k] = INF_F32
        prev = lbl

    prev = 0 if closed_border else src[n - 1]
    d_val = 0 if closed_border else -1
    for k in range(n - 1, -1, -1):
        lbl = src[k]
        if lbl == 0:
            d_val = 0
        else:
            if lbl != prev:
                d_val = 1
                if s2_f32 < dst[k]:
                    dst[k] = s2_f32
            elif d_val >= 0:
                d_val += 1
                sq = np.float32(s2 * (np.float64(d_val) * np.float64(d_val)))
                if sq < dst[k]:
                    dst[k] = sq
        prev = lbl


############################################
### CPU 1D Exact O(N) Division-Free Parabolic Envelope
############################################

@njit(cache=True)
def _parabola_1d_u32_inplace(f, v, gv, n, left_closed, right_closed):
    """Exact O(n) division-free 1D EDT in-place on uint32 squared distances."""
    k = -1
    if left_closed:
        k = 0
        v[0] = np.int32(-1)
        gv[0] = np.int64(1)

    for q in range(n):
        fq = f[q]
        if fq >= INF_U32:
            continue
        gq = np.int64(fq) + np.int64(q) * np.int64(q)
        while k >= 1:
            p1 = np.int64(v[k - 1])
            p2 = np.int64(v[k])
            g2 = gv[k]
            if (g2 - gv[k - 1]) * (q - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v[k] = np.int32(q)
        gv[k] = gq

    if right_closed:
        q = n
        gq = np.int64(n) * np.int64(n)
        while k >= 1:
            p1 = np.int64(v[k - 1])
            p2 = np.int64(v[k])
            g2 = gv[k]
            if (g2 - gv[k - 1]) * (q - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v[k] = np.int32(q)
        gv[k] = gq

    if k < 0:
        for q in range(n):
            f[q] = INF_U32
        return

    idx = 0
    u = np.int64(v[0])
    gu = gv[0]
    for q in range(n):
        q2 = np.int64(q) * np.int64(2)
        while idx < k:
            u_next = np.int64(v[idx + 1])
            gu_next = gv[idx + 1]
            if gu_next - gu <= q2 * (u_next - u):
                idx += 1
                u = u_next
                gu = gu_next
            else:
                break
        f[q] = np.uint32(gu - q2 * u + np.int64(q) * np.int64(q))


@njit(cache=True)
def _parabola_1d_f32_inplace(f, v, gv, fv, n, scale, left_closed, right_closed):
    """Exact O(n) division-free 1D EDT in-place on float32 squared distances."""
    s2 = np.float64(scale) * np.float64(scale)
    inv_s2 = 1.0 / s2
    k = -1
    if left_closed:
        k = 0
        v[0] = np.int32(-1)
        gv[0] = 1.0
        fv[0] = 0.0

    for q in range(n):
        fq = f[q]
        if fq >= INF_F32:
            continue
        fq_f = np.float64(fq)
        qf = np.float64(q)
        gq = fq_f * inv_s2 + qf * qf
        while k >= 1:
            p1 = np.float64(v[k - 1])
            p2 = np.float64(v[k])
            g2 = gv[k]
            if (g2 - gv[k - 1]) * (qf - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v[k] = np.int32(q)
        gv[k] = gq
        fv[k] = fq_f

    if right_closed:
        qf = np.float64(n)
        gq = qf * qf
        while k >= 1:
            p1 = np.float64(v[k - 1])
            p2 = np.float64(v[k])
            g2 = gv[k]
            if (g2 - gv[k - 1]) * (qf - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v[k] = np.int32(n)
        gv[k] = gq
        fv[k] = 0.0

    if k < 0:
        for q in range(n):
            f[q] = INF_F32
        return

    idx = 0
    u = np.float64(v[0])
    gu = gv[0]
    fu = fv[0]
    for q in range(n):
        qf = np.float64(q)
        q2 = 2.0 * qf
        while idx < k:
            u_next = np.float64(v[idx + 1])
            gu_next = gv[idx + 1]
            if gu_next - gu <= q2 * (u_next - u):
                idx += 1
                u = u_next
                gu = gu_next
                fu = fv[idx]
            else:
                break
        diff = qf - u
        f[q] = np.float32(fu + s2 * diff * diff)


@njit(cache=True)
def _parabola_1d_multilabel_u32_inplace(f, ref, v, gv, n, closed_border):
    """Exact O(n) 1D multilabel EDT in-place: processes each contiguous label run."""
    pos = 0
    while pos < n:
        lbl = ref[pos]
        if lbl == 0:
            f[pos] = np.uint32(0)
            pos += 1
            continue
        start = pos
        pos += 1
        while pos < n and ref[pos] == lbl:
            pos += 1
        end = pos
        m = end - start
        left_closed = (start > 0) or closed_border
        right_closed = (end < n) or closed_border
        _parabola_1d_u32_inplace(f[start:end], v, gv, m, left_closed, right_closed)


@njit(cache=True)
def _parabola_1d_multilabel_f32_inplace(f, ref, v, gv, fv, n, scale, closed_border):
    """Exact O(n) 1D multilabel anisotropic EDT in-place."""
    pos = 0
    while pos < n:
        lbl = ref[pos]
        if lbl == 0:
            f[pos] = np.float32(0.0)
            pos += 1
            continue
        start = pos
        pos += 1
        while pos < n and ref[pos] == lbl:
            pos += 1
        end = pos
        m = end - start
        left_closed = (start > 0) or closed_border
        right_closed = (end < n) or closed_border
        _parabola_1d_f32_inplace(f[start:end], v, gv, fv, m, scale, left_closed, right_closed)


############################################
### CPU 3D / 2D Tiled Parallel Passes (Isotropic uint32)
############################################

@njit(parallel=True, cache=True)
def _cpu_3d_pass_z_u32(A, B, closed_border, multilabel):
    w, h, d = A.shape
    for i in prange(w):
        for j in range(h):
            if multilabel:
                _pass1_line_multilabel_u32(A[i, j], B[i, j], d, closed_border)
            else:
                _pass1_line_u32(A[i, j], B[i, j], d, closed_border)


@njit(parallel=True, cache=True)
def _cpu_3d_pass_y_u32(B, closed_border, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    n_chunks = min(nt, w)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        i_start = (tid * w) // n_chunks
        i_end = ((tid + 1) * w) // n_chunks
        buf = np.empty((TILE, h), dtype=np.uint32)
        v = np.empty(h + 2, dtype=np.int32)
        gv = np.empty(h + 2, dtype=np.int64)
        for i in range(i_start, i_end):
            for k0 in range(0, d, TILE):
                tk = min(TILE, d - k0)
                tile_nz = np.uint32(0)
                for j in range(h):
                    for t in range(tk):
                        val = B[i, j, k0 + t]
                        buf[t, j] = val
                        tile_nz |= val
                if tile_nz == 0:
                    continue
                for t in range(tk):
                    any_nz = np.uint32(0)
                    for j in range(h):
                        any_nz |= buf[t, j]
                    if any_nz != 0:
                        _parabola_1d_u32_inplace(buf[t], v, gv, h, closed_border, closed_border)
                        if do_sqrt:
                            if h > 0 and buf[t, 0] == INF_U32:
                                for j in range(h):
                                    buf[t, j] = INF_F32_BITS
                            else:
                                for j in range(h):
                                    val_f = np.float32(math.sqrt(np.float64(buf[t, j])))
                                    buf[t, j] = val_f.view(np.uint32)
                for j in range(h):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf[t, j]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_x_u32(B, closed_border, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    n_chunks = min(nt, h)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        j_start = (tid * h) // n_chunks
        j_end = ((tid + 1) * h) // n_chunks
        buf = np.empty((TILE, w), dtype=np.uint32)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.int64)
        for j in range(j_start, j_end):
            for k0 in range(0, d, TILE):
                tk = min(TILE, d - k0)
                tile_nz = np.uint32(0)
                for i in range(w):
                    for t in range(tk):
                        val = B[i, j, k0 + t]
                        buf[t, i] = val
                        tile_nz |= val
                if tile_nz == 0:
                    continue
                for t in range(tk):
                    any_nz = np.uint32(0)
                    for i in range(w):
                        any_nz |= buf[t, i]
                    if any_nz != 0:
                        _parabola_1d_u32_inplace(buf[t], v, gv, w, closed_border, closed_border)
                        if do_sqrt:
                            if w > 0 and buf[t, 0] == INF_U32:
                                for i in range(w):
                                    buf[t, i] = INF_F32_BITS
                            else:
                                for i in range(w):
                                    val_f = np.float32(math.sqrt(np.float64(buf[t, i])))
                                    buf[t, i] = val_f.view(np.uint32)
                for i in range(w):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf[t, i]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_y_multilabel_u32(B, A, closed_border, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    n_chunks = min(nt, w)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        i_start = (tid * w) // n_chunks
        i_end = ((tid + 1) * w) // n_chunks
        buf = np.empty((TILE, h), dtype=np.uint32)
        rbuf = np.empty((TILE, h), dtype=A.dtype)
        v = np.empty(h + 2, dtype=np.int32)
        gv = np.empty(h + 2, dtype=np.int64)
        for i in range(i_start, i_end):
            for k0 in range(0, d, TILE):
                tk = min(TILE, d - k0)
                for j in range(h):
                    for t in range(tk):
                        buf[t, j] = B[i, j, k0 + t]
                        rbuf[t, j] = A[i, j, k0 + t]
                for t in range(tk):
                    _parabola_1d_multilabel_u32_inplace(buf[t], rbuf[t], v, gv, h, closed_border)
                    if do_sqrt:
                        if h > 0 and buf[t, 0] == INF_U32:
                            for j in range(h):
                                buf[t, j] = INF_F32_BITS
                        else:
                            for j in range(h):
                                val_f = np.float32(math.sqrt(np.float64(buf[t, j])))
                                buf[t, j] = val_f.view(np.uint32)
                for j in range(h):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf[t, j]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_x_multilabel_u32(B, A, closed_border, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    n_chunks = min(nt, h)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        j_start = (tid * h) // n_chunks
        j_end = ((tid + 1) * h) // n_chunks
        buf = np.empty((TILE, w), dtype=np.uint32)
        rbuf = np.empty((TILE, w), dtype=A.dtype)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.int64)
        for j in range(j_start, j_end):
            for k0 in range(0, d, TILE):
                tk = min(TILE, d - k0)
                for i in range(w):
                    for t in range(tk):
                        buf[t, i] = B[i, j, k0 + t]
                        rbuf[t, i] = A[i, j, k0 + t]
                for t in range(tk):
                    _parabola_1d_multilabel_u32_inplace(buf[t], rbuf[t], v, gv, w, closed_border)
                    if do_sqrt:
                        if w > 0 and buf[t, 0] == INF_U32:
                            for i in range(w):
                                buf[t, i] = INF_F32_BITS
                        else:
                            for i in range(w):
                                val_f = np.float32(math.sqrt(np.float64(buf[t, i])))
                                buf[t, i] = val_f.view(np.uint32)
                for i in range(w):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf[t, i]


############################################
### CPU 3D / 2D Tiled Parallel Passes (Anisotropic float32)
############################################

@njit(parallel=True, cache=True)
def _cpu_3d_pass_z_f32(A, B, closed_border, scale, multilabel):
    w, h, d = A.shape
    for i in prange(w):
        for j in range(h):
            if multilabel:
                _pass1_line_multilabel_f32(A[i, j], B[i, j], d, closed_border, scale)
            else:
                _pass1_line_f32(A[i, j], B[i, j], d, closed_border, scale)


@njit(parallel=True, cache=True)
def _cpu_3d_pass_y_f32(B, closed_border, scale, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    n_chunks = min(nt, w)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        i_start = (tid * w) // n_chunks
        i_end = ((tid + 1) * w) // n_chunks
        buf = np.empty((TILE, h), dtype=np.float32)
        v = np.empty(h + 2, dtype=np.int32)
        gv = np.empty(h + 2, dtype=np.float64)
        fv = np.empty(h + 2, dtype=np.float64)
        for i in range(i_start, i_end):
            for k0 in range(0, d, TILE):
                tk = min(TILE, d - k0)
                any_tile = False
                for j in range(h):
                    for t in range(tk):
                        val = B[i, j, k0 + t]
                        buf[t, j] = val
                        if val != 0.0:
                            any_tile = True
                if not any_tile:
                    continue
                for t in range(tk):
                    _parabola_1d_f32_inplace(buf[t], v, gv, fv, h, scale, closed_border, closed_border)
                    if do_sqrt:
                        for j in range(h):
                            buf[t, j] = np.float32(math.sqrt(np.float64(buf[t, j])))
                for j in range(h):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf[t, j]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_x_f32(B, closed_border, scale, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    n_chunks = min(nt, h)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        j_start = (tid * h) // n_chunks
        j_end = ((tid + 1) * h) // n_chunks
        buf = np.empty((TILE, w), dtype=np.float32)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.float64)
        fv = np.empty(w + 2, dtype=np.float64)
        for j in range(j_start, j_end):
            for k0 in range(0, d, TILE):
                tk = min(TILE, d - k0)
                any_tile = False
                for i in range(w):
                    for t in range(tk):
                        val = B[i, j, k0 + t]
                        buf[t, i] = val
                        if val != 0.0:
                            any_tile = True
                if not any_tile:
                    continue
                for t in range(tk):
                    _parabola_1d_f32_inplace(buf[t], v, gv, fv, w, scale, closed_border, closed_border)
                    if do_sqrt:
                        for i in range(w):
                            buf[t, i] = np.float32(math.sqrt(np.float64(buf[t, i])))
                for i in range(w):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf[t, i]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_y_multilabel_f32(B, A, closed_border, scale, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    n_chunks = min(nt, w)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        i_start = (tid * w) // n_chunks
        i_end = ((tid + 1) * w) // n_chunks
        buf = np.empty((TILE, h), dtype=np.float32)
        rbuf = np.empty((TILE, h), dtype=A.dtype)
        v = np.empty(h + 2, dtype=np.int32)
        gv = np.empty(h + 2, dtype=np.float64)
        fv = np.empty(h + 2, dtype=np.float64)
        for i in range(i_start, i_end):
            for k0 in range(0, d, TILE):
                tk = min(TILE, d - k0)
                for j in range(h):
                    for t in range(tk):
                        buf[t, j] = B[i, j, k0 + t]
                        rbuf[t, j] = A[i, j, k0 + t]
                for t in range(tk):
                    _parabola_1d_multilabel_f32_inplace(buf[t], rbuf[t], v, gv, fv, h, scale, closed_border)
                    if do_sqrt:
                        for j in range(h):
                            buf[t, j] = np.float32(math.sqrt(np.float64(buf[t, j])))
                for j in range(h):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf[t, j]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_x_multilabel_f32(B, A, closed_border, scale, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    n_chunks = min(nt, h)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        j_start = (tid * h) // n_chunks
        j_end = ((tid + 1) * h) // n_chunks
        buf = np.empty((TILE, w), dtype=np.float32)
        rbuf = np.empty((TILE, w), dtype=A.dtype)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.float64)
        fv = np.empty(w + 2, dtype=np.float64)
        for j in range(j_start, j_end):
            for k0 in range(0, d, TILE):
                tk = min(TILE, d - k0)
                for i in range(w):
                    for t in range(tk):
                        buf[t, i] = B[i, j, k0 + t]
                        rbuf[t, i] = A[i, j, k0 + t]
                for t in range(tk):
                    _parabola_1d_multilabel_f32_inplace(buf[t], rbuf[t], v, gv, fv, w, scale, closed_border)
                    if do_sqrt:
                        for i in range(w):
                            buf[t, i] = np.float32(math.sqrt(np.float64(buf[t, i])))
                for i in range(w):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf[t, i]


############################################
### CPU 2D Fast Passes
############################################

@njit(parallel=True, cache=True)
def _cpu_2d_pass_y_u32(A, B, closed_border, multilabel):
    w, h = A.shape
    for i in prange(w):
        if multilabel:
            _pass1_line_multilabel_u32(A[i], B[i], h, closed_border)
        else:
            _pass1_line_u32(A[i], B[i], h, closed_border)


@njit(parallel=True, cache=True)
def _cpu_2d_pass_x_u32(B, closed_border, do_sqrt, nt):
    w, h = B.shape
    TILE = _CPU_TILE
    n_tiles = (h + TILE - 1) // TILE
    n_chunks = min(nt, n_tiles)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        t_start = (tid * n_tiles) // n_chunks
        t_end = ((tid + 1) * n_tiles) // n_chunks
        buf = np.empty((TILE, w), dtype=np.uint32)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.int64)
        for tb in range(t_start, t_end):
            j0 = tb * TILE
            tj = min(TILE, h - j0)
            tile_nz = np.uint32(0)
            for i in range(w):
                for t in range(tj):
                    val = B[i, j0 + t]
                    buf[t, i] = val
                    tile_nz |= val
            if tile_nz == 0:
                continue
            for t in range(tj):
                any_nz = np.uint32(0)
                for i in range(w):
                    any_nz |= buf[t, i]
                if any_nz != 0:
                    _parabola_1d_u32_inplace(buf[t], v, gv, w, closed_border, closed_border)
                    if do_sqrt:
                        if w > 0 and buf[t, 0] == INF_U32:
                            for i in range(w):
                                buf[t, i] = INF_F32_BITS
                        else:
                            for i in range(w):
                                val_f = np.float32(math.sqrt(np.float64(buf[t, i])))
                                buf[t, i] = val_f.view(np.uint32)
            for i in range(w):
                for t in range(tj):
                    B[i, j0 + t] = buf[t, i]


@njit(parallel=True, cache=True)
def _cpu_2d_pass_x_multilabel_u32(B, A, closed_border, do_sqrt, nt):
    w, h = B.shape
    TILE = _CPU_TILE
    n_tiles = (h + TILE - 1) // TILE
    n_chunks = min(nt, n_tiles)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        t_start = (tid * n_tiles) // n_chunks
        t_end = ((tid + 1) * n_tiles) // n_chunks
        buf = np.empty((TILE, w), dtype=np.uint32)
        rbuf = np.empty((TILE, w), dtype=A.dtype)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.int64)
        for tb in range(t_start, t_end):
            j0 = tb * TILE
            tj = min(TILE, h - j0)
            for i in range(w):
                for t in range(tj):
                    buf[t, i] = B[i, j0 + t]
                    rbuf[t, i] = A[i, j0 + t]
            for t in range(tj):
                _parabola_1d_multilabel_u32_inplace(buf[t], rbuf[t], v, gv, w, closed_border)
                if do_sqrt:
                    if w > 0 and buf[t, 0] == INF_U32:
                        for i in range(w):
                            buf[t, i] = INF_F32_BITS
                    else:
                        for i in range(w):
                            val_f = np.float32(math.sqrt(np.float64(buf[t, i])))
                            buf[t, i] = val_f.view(np.uint32)
            for i in range(w):
                for t in range(tj):
                    B[i, j0 + t] = buf[t, i]


@njit(parallel=True, cache=True)
def _cpu_2d_pass_y_f32(A, B, closed_border, scale, multilabel):
    w, h = A.shape
    for i in prange(w):
        if multilabel:
            _pass1_line_multilabel_f32(A[i], B[i], h, closed_border, scale)
        else:
            _pass1_line_f32(A[i], B[i], h, closed_border, scale)


@njit(parallel=True, cache=True)
def _cpu_2d_pass_x_f32(B, closed_border, scale, do_sqrt, nt):
    w, h = B.shape
    TILE = _CPU_TILE
    n_tiles = (h + TILE - 1) // TILE
    n_chunks = min(nt, n_tiles)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        t_start = (tid * n_tiles) // n_chunks
        t_end = ((tid + 1) * n_tiles) // n_chunks
        buf = np.empty((TILE, w), dtype=np.float32)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.float64)
        fv = np.empty(w + 2, dtype=np.float64)
        for tb in range(t_start, t_end):
            j0 = tb * TILE
            tj = min(TILE, h - j0)
            any_tile = False
            for i in range(w):
                for t in range(tj):
                    val = B[i, j0 + t]
                    buf[t, i] = val
                    if val != 0.0:
                        any_tile = True
            if not any_tile:
                continue
            for t in range(tj):
                _parabola_1d_f32_inplace(buf[t], v, gv, fv, w, scale, closed_border, closed_border)
                if do_sqrt:
                    for i in range(w):
                        buf[t, i] = np.float32(math.sqrt(np.float64(buf[t, i])))
            for i in range(w):
                for t in range(tj):
                    B[i, j0 + t] = buf[t, i]


@njit(parallel=True, cache=True)
def _cpu_2d_pass_x_multilabel_f32(B, A, closed_border, scale, do_sqrt, nt):
    w, h = B.shape
    TILE = _CPU_TILE
    n_tiles = (h + TILE - 1) // TILE
    n_chunks = min(nt, n_tiles)
    if n_chunks < 1:
        n_chunks = 1
    for tid in prange(n_chunks):
        t_start = (tid * n_tiles) // n_chunks
        t_end = ((tid + 1) * n_tiles) // n_chunks
        buf = np.empty((TILE, w), dtype=np.float32)
        rbuf = np.empty((TILE, w), dtype=A.dtype)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.float64)
        fv = np.empty(w + 2, dtype=np.float64)
        for tb in range(t_start, t_end):
            j0 = tb * TILE
            tj = min(TILE, h - j0)
            for i in range(w):
                for t in range(tj):
                    buf[t, i] = B[i, j0 + t]
                    rbuf[t, i] = A[i, j0 + t]
            for t in range(tj):
                _parabola_1d_multilabel_f32_inplace(buf[t], rbuf[t], v, gv, fv, w, scale, closed_border)
                if do_sqrt:
                    for i in range(w):
                        buf[t, i] = np.float32(math.sqrt(np.float64(buf[t, i])))
            for i in range(w):
                for t in range(tj):
                    B[i, j0 + t] = buf[t, i]


############################################
### CPU Serial 3D Passes (for jit_edt_cpu)
############################################

@njit(cache=True)
def _cpu_3d_serial_f32(A, B, closed_border, sx, sy, sz, do_sqrt):
    w, h, d = A.shape
    TILE = _CPU_TILE

    # Pass Z (fused init)
    for i in range(w):
        for j in range(h):
            _pass1_line_f32(A[i, j], B[i, j], d, closed_border, sz)

    # Pass Y
    if h > 1:
        buf_y = np.empty((TILE, h), dtype=np.float32)
        vy = np.empty(h + 2, dtype=np.int32)
        gvy = np.empty(h + 2, dtype=np.float64)
        fvy = np.empty(h + 2, dtype=np.float64)
        for i in range(w):
            for k0 in range(0, d, TILE):
                tk = min(TILE, d - k0)
                any_tile = False
                for j in range(h):
                    for t in range(tk):
                        val = B[i, j, k0 + t]
                        buf_y[t, j] = val
                        if val != 0.0:
                            any_tile = True
                if not any_tile:
                    continue
                for t in range(tk):
                    _parabola_1d_f32_inplace(buf_y[t], vy, gvy, fvy, h, sy, closed_border, closed_border)
                for j in range(h):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf_y[t, j]

    # Pass X (fused sqrt)
    if w > 1:
        buf_x = np.empty((TILE, w), dtype=np.float32)
        vx = np.empty(w + 2, dtype=np.int32)
        gvx = np.empty(w + 2, dtype=np.float64)
        fvx = np.empty(w + 2, dtype=np.float64)
        for j in range(h):
            for k0 in range(0, d, TILE):
                tk = min(TILE, d - k0)
                any_tile = False
                for i in range(w):
                    for t in range(tk):
                        val = B[i, j, k0 + t]
                        buf_x[t, i] = val
                        if val != 0.0:
                            any_tile = True
                if not any_tile:
                    continue
                for t in range(tk):
                    _parabola_1d_f32_inplace(buf_x[t], vx, gvx, fvx, w, sx, closed_border, closed_border)
                    if do_sqrt:
                        for i in range(w):
                            buf_x[t, i] = np.float32(math.sqrt(np.float64(buf_x[t, i])))
                for i in range(w):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf_x[t, i]
    elif do_sqrt:
        for i in range(w):
            for j in range(h):
                for k in range(d):
                    B[i, j, k] = np.float32(math.sqrt(np.float64(B[i, j, k])))


############################################
### Legacy / General Single-Pass CPU Functions (used by edt_cpu_in_disk etc.)
############################################

@njit(parallel=True, cache=True)
def single_pass_erosion(array, closed_border, axis, scale=False):
    w, h, d = array.shape
    s = 1.0 if scale == False else np.float64(scale)
    if axis == "x":
        for i in prange(h):
            buf = np.empty(w, dtype=np.float32)
            v = np.empty(w + 2, dtype=np.int32)
            gv = np.empty(w + 2, dtype=np.float64)
            fv = np.empty(w + 2, dtype=np.float64)
            for j in range(d):
                for k in range(w):
                    val = array[k, i, j]
                    buf[k] = INF_F32 if val >= INF else np.float32(val)
                _parabola_1d_f32_inplace(buf, v, gv, fv, w, s, closed_border, closed_border)
                for k in range(w):
                    array[k, i, j] = buf[k]
    elif axis == "y":
        for i in prange(w):
            buf = np.empty(h, dtype=np.float32)
            v = np.empty(h + 2, dtype=np.int32)
            gv = np.empty(h + 2, dtype=np.float64)
            fv = np.empty(h + 2, dtype=np.float64)
            for j in range(d):
                for k in range(h):
                    val = array[i, k, j]
                    buf[k] = INF_F32 if val >= INF else np.float32(val)
                _parabola_1d_f32_inplace(buf, v, gv, fv, h, s, closed_border, closed_border)
                for k in range(h):
                    array[i, k, j] = buf[k]
    elif axis == "z":
        for i in prange(w):
            buf = np.empty(d, dtype=np.float32)
            v = np.empty(d + 2, dtype=np.int32)
            gv = np.empty(d + 2, dtype=np.float64)
            fv = np.empty(d + 2, dtype=np.float64)
            for j in range(h):
                for k in range(d):
                    val = array[i, j, k]
                    buf[k] = INF_F32 if val >= INF else np.float32(val)
                _parabola_1d_f32_inplace(buf, v, gv, fv, d, s, closed_border, closed_border)
                for k in range(d):
                    array[i, j, k] = buf[k]


@njit(parallel=False, cache=True)
def single_pass_erosion_serial(array, closed_border, axis, scale=False):
    w, h, d = array.shape
    s = 1.0 if scale == False else np.float64(scale)
    if axis == "x":
        buf = np.empty(w, dtype=np.float32)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.float64)
        fv = np.empty(w + 2, dtype=np.float64)
        for i in range(h):
            for j in range(d):
                for k in range(w):
                    val = array[k, i, j]
                    buf[k] = INF_F32 if val >= INF else np.float32(val)
                _parabola_1d_f32_inplace(buf, v, gv, fv, w, s, closed_border, closed_border)
                for k in range(w):
                    array[k, i, j] = buf[k]
    elif axis == "y":
        buf = np.empty(h, dtype=np.float32)
        v = np.empty(h + 2, dtype=np.int32)
        gv = np.empty(h + 2, dtype=np.float64)
        fv = np.empty(h + 2, dtype=np.float64)
        for i in range(w):
            for j in range(d):
                for k in range(h):
                    val = array[i, k, j]
                    buf[k] = INF_F32 if val >= INF else np.float32(val)
                _parabola_1d_f32_inplace(buf, v, gv, fv, h, s, closed_border, closed_border)
                for k in range(h):
                    array[i, k, j] = buf[k]
    elif axis == "z":
        buf = np.empty(d, dtype=np.float32)
        v = np.empty(d + 2, dtype=np.int32)
        gv = np.empty(d + 2, dtype=np.float64)
        fv = np.empty(d + 2, dtype=np.float64)
        for i in range(w):
            for j in range(h):
                for k in range(d):
                    val = array[i, j, k]
                    buf[k] = INF_F32 if val >= INF else np.float32(val)
                _parabola_1d_f32_inplace(buf, v, gv, fv, d, s, closed_border, closed_border)
                for k in range(d):
                    array[i, j, k] = buf[k]


@njit(parallel=True, cache=True)
def single_pass_erosion_multilabel(array, reference, closed_border, axis, scale=False):
    w, h, d = array.shape
    s = 1.0 if scale == False else np.float64(scale)
    if axis == "x":
        for i in prange(h):
            buf = np.empty(w, dtype=np.float32)
            rbuf = np.empty(w, dtype=reference.dtype)
            v = np.empty(w + 2, dtype=np.int32)
            gv = np.empty(w + 2, dtype=np.float64)
            fv = np.empty(w + 2, dtype=np.float64)
            for j in range(d):
                for k in range(w):
                    val = array[k, i, j]
                    buf[k] = INF_F32 if val >= INF else np.float32(val)
                    rbuf[k] = reference[k, i, j]
                _parabola_1d_multilabel_f32_inplace(buf, rbuf, v, gv, fv, w, s, closed_border)
                for k in range(w):
                    array[k, i, j] = buf[k]
    elif axis == "y":
        for i in prange(w):
            buf = np.empty(h, dtype=np.float32)
            rbuf = np.empty(h, dtype=reference.dtype)
            v = np.empty(h + 2, dtype=np.int32)
            gv = np.empty(h + 2, dtype=np.float64)
            fv = np.empty(h + 2, dtype=np.float64)
            for j in range(d):
                for k in range(h):
                    val = array[i, k, j]
                    buf[k] = INF_F32 if val >= INF else np.float32(val)
                    rbuf[k] = reference[i, k, j]
                _parabola_1d_multilabel_f32_inplace(buf, rbuf, v, gv, fv, h, s, closed_border)
                for k in range(h):
                    array[i, k, j] = buf[k]
    elif axis == "z":
        for i in prange(w):
            buf = np.empty(d, dtype=np.float32)
            rbuf = np.empty(d, dtype=reference.dtype)
            v = np.empty(d + 2, dtype=np.int32)
            gv = np.empty(d + 2, dtype=np.float64)
            fv = np.empty(d + 2, dtype=np.float64)
            for j in range(h):
                for k in range(d):
                    val = array[i, j, k]
                    buf[k] = INF_F32 if val >= INF else np.float32(val)
                    rbuf[k] = reference[i, j, k]
                _parabola_1d_multilabel_f32_inplace(buf, rbuf, v, gv, fv, d, s, closed_border)
                for k in range(d):
                    array[i, j, k] = buf[k]


############################################
### CUDA Static O(N) EDT Kernels
############################################

# --- Pass 1: Axis X (100% coalesced along z, O(w) linear scan, 0 workspace) ---

@cuda.jit
def gpu_pass1_x_u32(A, B, closed_border):
    w, h, d = A.shape
    z = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    if y >= h or z >= d:
        return

    d_val = 0 if closed_border else -1
    for x in range(w):
        if A[x, y, z] == 0:
            d_val = 0
            B[x, y, z] = uint32(0)
        else:
            if d_val >= 0:
                d_val += 1
                B[x, y, z] = uint32(d_val * d_val)
            else:
                B[x, y, z] = INF_U32

    d_val = 0 if closed_border else -1
    for x in range(w - 1, -1, -1):
        if A[x, y, z] == 0:
            d_val = 0
        elif d_val >= 0:
            d_val += 1
            sq = uint32(d_val * d_val)
            if sq < B[x, y, z]:
                B[x, y, z] = sq


@cuda.jit
def gpu_pass1_x_f32(A, B, closed_border, scale):
    w, h, d = A.shape
    z = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    if y >= h or z >= d:
        return

    s2 = float64(scale) * float64(scale)
    d_val = 0 if closed_border else -1
    for x in range(w):
        if A[x, y, z] == 0:
            d_val = 0
            B[x, y, z] = float32(0.0)
        else:
            if d_val >= 0:
                d_val += 1
                B[x, y, z] = float32(s2 * (float64(d_val) * float64(d_val)))
            else:
                B[x, y, z] = INF_F32

    d_val = 0 if closed_border else -1
    for x in range(w - 1, -1, -1):
        if A[x, y, z] == 0:
            d_val = 0
        elif d_val >= 0:
            d_val += 1
            sq = float32(s2 * (float64(d_val) * float64(d_val)))
            if sq < B[x, y, z]:
                B[x, y, z] = sq


@cuda.jit
def gpu_pass1_x_multilabel_u32(A, B, closed_border):
    w, h, d = A.shape
    z = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    if y >= h or z >= d:
        return

    prev = 0 if closed_border else A[0, y, z]
    d_val = 0 if closed_border else -1
    for x in range(w):
        lbl = A[x, y, z]
        if lbl == 0:
            d_val = 0
            B[x, y, z] = uint32(0)
        else:
            if lbl != prev:
                d_val = 1
                B[x, y, z] = uint32(1)
            elif d_val >= 0:
                d_val += 1
                B[x, y, z] = uint32(d_val * d_val)
            else:
                B[x, y, z] = INF_U32
        prev = lbl

    prev = 0 if closed_border else A[w - 1, y, z]
    d_val = 0 if closed_border else -1
    for x in range(w - 1, -1, -1):
        lbl = A[x, y, z]
        if lbl == 0:
            d_val = 0
        else:
            if lbl != prev:
                d_val = 1
                if uint32(1) < B[x, y, z]:
                    B[x, y, z] = uint32(1)
            elif d_val >= 0:
                d_val += 1
                sq = uint32(d_val * d_val)
                if sq < B[x, y, z]:
                    B[x, y, z] = sq
        prev = lbl


@cuda.jit
def gpu_pass1_x_multilabel_f32(A, B, closed_border, scale):
    w, h, d = A.shape
    z = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    if y >= h or z >= d:
        return

    s2 = float64(scale) * float64(scale)
    s2_f32 = float32(s2)
    prev = 0 if closed_border else A[0, y, z]
    d_val = 0 if closed_border else -1
    for x in range(w):
        lbl = A[x, y, z]
        if lbl == 0:
            d_val = 0
            B[x, y, z] = float32(0.0)
        else:
            if lbl != prev:
                d_val = 1
                B[x, y, z] = s2_f32
            elif d_val >= 0:
                d_val += 1
                B[x, y, z] = float32(s2 * (float64(d_val) * float64(d_val)))
            else:
                B[x, y, z] = INF_F32
        prev = lbl

    prev = 0 if closed_border else A[w - 1, y, z]
    d_val = 0 if closed_border else -1
    for x in range(w - 1, -1, -1):
        lbl = A[x, y, z]
        if lbl == 0:
            d_val = 0
        else:
            if lbl != prev:
                d_val = 1
                if s2_f32 < B[x, y, z]:
                    B[x, y, z] = s2_f32
            elif d_val >= 0:
                d_val += 1
                sq = float32(s2 * (float64(d_val) * float64(d_val)))
                if sq < B[x, y, z]:
                    B[x, y, z] = sq
        prev = lbl


# --- Device helper: 1D parabolic envelope on a segment using SoA workspace ---

@cuda.jit(device=True)
def _gpu_eval_run_u32_y(B, x, z, start, end, v_ws, g_ws, tid, left_closed, right_closed, do_sqrt):
    m = end - start
    k = -1
    if left_closed:
        k = 0
        v_ws[0, tid] = int32(-1)
        g_ws[0, tid] = int64(1)

    for q in range(m):
        fq = B[x, start + q, z]
        if fq >= INF_U32:
            continue
        gq = int64(fq) + int64(q) * int64(q)
        while k >= 1:
            p1 = int64(v_ws[k - 1, tid])
            p2 = int64(v_ws[k, tid])
            g2 = g_ws[k, tid]
            if (g2 - g_ws[k - 1, tid]) * (q - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v_ws[k, tid] = int32(q)
        g_ws[k, tid] = gq

    if right_closed:
        q = m
        gq = int64(m) * int64(m)
        while k >= 1:
            p1 = int64(v_ws[k - 1, tid])
            p2 = int64(v_ws[k, tid])
            g2 = g_ws[k, tid]
            if (g2 - g_ws[k - 1, tid]) * (q - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v_ws[k, tid] = int32(q)
        g_ws[k, tid] = gq

    if k < 0:
        fill_val = INF_F32_BITS if do_sqrt else INF_U32
        for q in range(m):
            B[x, start + q, z] = fill_val
        return

    idx = 0
    u = int64(v_ws[0, tid])
    gu = g_ws[0, tid]
    for q in range(m):
        q2 = int64(q) * int64(2)
        while idx < k:
            u_next = int64(v_ws[idx + 1, tid])
            gu_next = g_ws[idx + 1, tid]
            if gu_next - gu <= q2 * (u_next - u):
                idx += 1
                u = u_next
                gu = gu_next
            else:
                break
        val = uint32(gu - q2 * u + int64(q) * int64(q))
        if do_sqrt:
            fval = float32(math.sqrt(float64(val)))
            B[x, start + q, z] = cuda.libdevice.float_as_int(fval)
        else:
            B[x, start + q, z] = val


@cuda.jit(device=True)
def _gpu_eval_run_u32_z(B, x, y, start, end, v_ws, g_ws, tid, left_closed, right_closed, do_sqrt):
    m = end - start
    k = -1
    if left_closed:
        k = 0
        v_ws[0, tid] = int32(-1)
        g_ws[0, tid] = int64(1)

    for q in range(m):
        fq = B[x, y, start + q]
        if fq >= INF_U32:
            continue
        gq = int64(fq) + int64(q) * int64(q)
        while k >= 1:
            p1 = int64(v_ws[k - 1, tid])
            p2 = int64(v_ws[k, tid])
            g2 = g_ws[k, tid]
            if (g2 - g_ws[k - 1, tid]) * (q - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v_ws[k, tid] = int32(q)
        g_ws[k, tid] = gq

    if right_closed:
        q = m
        gq = int64(m) * int64(m)
        while k >= 1:
            p1 = int64(v_ws[k - 1, tid])
            p2 = int64(v_ws[k, tid])
            g2 = g_ws[k, tid]
            if (g2 - g_ws[k - 1, tid]) * (q - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v_ws[k, tid] = int32(q)
        g_ws[k, tid] = gq

    if k < 0:
        fill_val = INF_F32_BITS if do_sqrt else INF_U32
        for q in range(m):
            B[x, y, start + q] = fill_val
        return

    idx = 0
    u = int64(v_ws[0, tid])
    gu = g_ws[0, tid]
    for q in range(m):
        q2 = int64(q) * int64(2)
        while idx < k:
            u_next = int64(v_ws[idx + 1, tid])
            gu_next = g_ws[idx + 1, tid]
            if gu_next - gu <= q2 * (u_next - u):
                idx += 1
                u = u_next
                gu = gu_next
            else:
                break
        val = uint32(gu - q2 * u + int64(q) * int64(q))
        if do_sqrt:
            fval = float32(math.sqrt(float64(val)))
            B[x, y, start + q] = cuda.libdevice.float_as_int(fval)
        else:
            B[x, y, start + q] = val


@cuda.jit(device=True)
def _gpu_eval_run_f32_y(B, x, z, start, end, v_ws, g_ws, f_ws, tid, scale, left_closed, right_closed, do_sqrt):
    m = end - start
    s2 = float64(scale) * float64(scale)
    inv_s2 = 1.0 / s2
    k = -1
    if left_closed:
        k = 0
        v_ws[0, tid] = int32(-1)
        g_ws[0, tid] = 1.0
        f_ws[0, tid] = float32(0.0)

    for q in range(m):
        fq = B[x, start + q, z]
        if fq >= INF_F32:
            continue
        qf = float64(q)
        gq = float64(fq) * inv_s2 + qf * qf
        while k >= 1:
            p1 = float64(v_ws[k - 1, tid])
            p2 = float64(v_ws[k, tid])
            g2 = g_ws[k, tid]
            if (g2 - g_ws[k - 1, tid]) * (qf - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v_ws[k, tid] = int32(q)
        g_ws[k, tid] = gq
        f_ws[k, tid] = fq

    if right_closed:
        qf = float64(m)
        gq = qf * qf
        while k >= 1:
            p1 = float64(v_ws[k - 1, tid])
            p2 = float64(v_ws[k, tid])
            g2 = g_ws[k, tid]
            if (g2 - g_ws[k - 1, tid]) * (qf - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v_ws[k, tid] = int32(m)
        g_ws[k, tid] = gq
        f_ws[k, tid] = float32(0.0)

    if k < 0:
        for q in range(m):
            B[x, start + q, z] = INF_F32
        return

    idx = 0
    u = float64(v_ws[0, tid])
    gu = g_ws[0, tid]
    fu = float64(f_ws[0, tid])
    for q in range(m):
        qf = float64(q)
        q2 = 2.0 * qf
        while idx < k:
            u_next = float64(v_ws[idx + 1, tid])
            gu_next = g_ws[idx + 1, tid]
            if gu_next - gu <= q2 * (u_next - u):
                idx += 1
                u = u_next
                gu = gu_next
                fu = float64(f_ws[idx, tid])
            else:
                break
        diff = qf - u
        val = fu + s2 * diff * diff
        if do_sqrt:
            B[x, start + q, z] = float32(math.sqrt(val))
        else:
            B[x, start + q, z] = float32(val)


@cuda.jit(device=True)
def _gpu_eval_run_f32_z(B, x, y, start, end, v_ws, g_ws, f_ws, tid, scale, left_closed, right_closed, do_sqrt):
    m = end - start
    s2 = float64(scale) * float64(scale)
    inv_s2 = 1.0 / s2
    k = -1
    if left_closed:
        k = 0
        v_ws[0, tid] = int32(-1)
        g_ws[0, tid] = 1.0
        f_ws[0, tid] = float32(0.0)

    for q in range(m):
        fq = B[x, y, start + q]
        if fq >= INF_F32:
            continue
        qf = float64(q)
        gq = float64(fq) * inv_s2 + qf * qf
        while k >= 1:
            p1 = float64(v_ws[k - 1, tid])
            p2 = float64(v_ws[k, tid])
            g2 = g_ws[k, tid]
            if (g2 - g_ws[k - 1, tid]) * (qf - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v_ws[k, tid] = int32(q)
        g_ws[k, tid] = gq
        f_ws[k, tid] = fq

    if right_closed:
        qf = float64(m)
        gq = qf * qf
        while k >= 1:
            p1 = float64(v_ws[k - 1, tid])
            p2 = float64(v_ws[k, tid])
            g2 = g_ws[k, tid]
            if (g2 - g_ws[k - 1, tid]) * (qf - p2) >= (gq - g2) * (p2 - p1):
                k -= 1
            else:
                break
        k += 1
        v_ws[k, tid] = int32(m)
        g_ws[k, tid] = gq
        f_ws[k, tid] = float32(0.0)

    if k < 0:
        for q in range(m):
            B[x, y, start + q] = INF_F32
        return

    idx = 0
    u = float64(v_ws[0, tid])
    gu = g_ws[0, tid]
    fu = float64(f_ws[0, tid])
    for q in range(m):
        qf = float64(q)
        q2 = 2.0 * qf
        while idx < k:
            u_next = float64(v_ws[idx + 1, tid])
            gu_next = g_ws[idx + 1, tid]
            if gu_next - gu <= q2 * (u_next - u):
                idx += 1
                u = u_next
                gu = gu_next
                fu = float64(f_ws[idx, tid])
            else:
                break
        diff = qf - u
        val = fu + s2 * diff * diff
        if do_sqrt:
            B[x, y, start + q] = float32(math.sqrt(val))
        else:
            B[x, y, start + q] = float32(val)


# --- Pass 2 (Y) & Pass 3 (Z) Kernels ---

@cuda.jit
def gpu_pass_y_u32(B, v_ws, g_ws, closed_border, do_sqrt):
    w, h, d = B.shape
    tid = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    stride = cuda.gridDim.x * cuda.blockDim.x
    total = w * d
    for line_idx in range(tid, total, stride):
        x = line_idx // d
        z = line_idx - x * d
        _gpu_eval_run_u32_y(B, x, z, 0, h, v_ws, g_ws, tid, closed_border, closed_border, do_sqrt)


@cuda.jit
def gpu_pass_z_u32(B, v_ws, g_ws, closed_border, do_sqrt):
    w, h, d = B.shape
    tid = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    stride = cuda.gridDim.x * cuda.blockDim.x
    total = w * h
    for line_idx in range(tid, total, stride):
        x = line_idx // h
        y = line_idx - x * h
        _gpu_eval_run_u32_z(B, x, y, 0, d, v_ws, g_ws, tid, closed_border, closed_border, do_sqrt)


@cuda.jit
def gpu_pass_y_multilabel_u32(B, ref, v_ws, g_ws, closed_border, do_sqrt):
    w, h, d = B.shape
    tid = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    stride = cuda.gridDim.x * cuda.blockDim.x
    total = w * d
    for line_idx in range(tid, total, stride):
        x = line_idx // d
        z = line_idx - x * d
        pos = 0
        while pos < h:
            lbl = ref[x, pos, z]
            if lbl == 0:
                B[x, pos, z] = uint32(0)
                pos += 1
                continue
            start = pos
            pos += 1
            while pos < h and ref[x, pos, z] == lbl:
                pos += 1
            end = pos
            left_closed = (start > 0) or closed_border
            right_closed = (end < h) or closed_border
            _gpu_eval_run_u32_y(B, x, z, start, end, v_ws, g_ws, tid, left_closed, right_closed, do_sqrt)


@cuda.jit
def gpu_pass_z_multilabel_u32(B, ref, v_ws, g_ws, closed_border, do_sqrt):
    w, h, d = B.shape
    tid = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    stride = cuda.gridDim.x * cuda.blockDim.x
    total = w * h
    for line_idx in range(tid, total, stride):
        x = line_idx // h
        y = line_idx - x * h
        pos = 0
        while pos < d:
            lbl = ref[x, y, pos]
            if lbl == 0:
                B[x, y, pos] = uint32(0)
                pos += 1
                continue
            start = pos
            pos += 1
            while pos < d and ref[x, y, pos] == lbl:
                pos += 1
            end = pos
            left_closed = (start > 0) or closed_border
            right_closed = (end < d) or closed_border
            _gpu_eval_run_u32_z(B, x, y, start, end, v_ws, g_ws, tid, left_closed, right_closed, do_sqrt)


@cuda.jit
def gpu_pass_y_f32(B, v_ws, g_ws, f_ws, closed_border, scale, do_sqrt):
    w, h, d = B.shape
    tid = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    stride = cuda.gridDim.x * cuda.blockDim.x
    total = w * d
    for line_idx in range(tid, total, stride):
        x = line_idx // d
        z = line_idx - x * d
        _gpu_eval_run_f32_y(B, x, z, 0, h, v_ws, g_ws, f_ws, tid, scale, closed_border, closed_border, do_sqrt)


@cuda.jit
def gpu_pass_z_f32(B, v_ws, g_ws, f_ws, closed_border, scale, do_sqrt):
    w, h, d = B.shape
    tid = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    stride = cuda.gridDim.x * cuda.blockDim.x
    total = w * h
    for line_idx in range(tid, total, stride):
        x = line_idx // h
        y = line_idx - x * h
        _gpu_eval_run_f32_z(B, x, y, 0, d, v_ws, g_ws, f_ws, tid, scale, closed_border, closed_border, do_sqrt)


@cuda.jit
def gpu_pass_y_multilabel_f32(B, ref, v_ws, g_ws, f_ws, closed_border, scale, do_sqrt):
    w, h, d = B.shape
    tid = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    stride = cuda.gridDim.x * cuda.blockDim.x
    total = w * d
    for line_idx in range(tid, total, stride):
        x = line_idx // d
        z = line_idx - x * d
        pos = 0
        while pos < h:
            lbl = ref[x, pos, z]
            if lbl == 0:
                B[x, pos, z] = float32(0.0)
                pos += 1
                continue
            start = pos
            pos += 1
            while pos < h and ref[x, pos, z] == lbl:
                pos += 1
            end = pos
            left_closed = (start > 0) or closed_border
            right_closed = (end < h) or closed_border
            _gpu_eval_run_f32_y(B, x, z, start, end, v_ws, g_ws, f_ws, tid, scale, left_closed, right_closed, do_sqrt)


@cuda.jit
def gpu_pass_z_multilabel_f32(B, ref, v_ws, g_ws, f_ws, closed_border, scale, do_sqrt):
    w, h, d = B.shape
    tid = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    stride = cuda.gridDim.x * cuda.blockDim.x
    total = w * h
    for line_idx in range(tid, total, stride):
        x = line_idx // h
        y = line_idx - x * h
        pos = 0
        while pos < d:
            lbl = ref[x, y, pos]
            if lbl == 0:
                B[x, y, pos] = float32(0.0)
                pos += 1
                continue
            start = pos
            pos += 1
            while pos < d and ref[x, y, pos] == lbl:
                pos += 1
            end = pos
            left_closed = (start > 0) or closed_border
            right_closed = (end < d) or closed_border
            _gpu_eval_run_f32_z(B, x, y, start, end, v_ws, g_ws, f_ws, tid, scale, left_closed, right_closed, do_sqrt)


@cuda.jit
def gpu_inplace_sqrt_u32(B):
    w, h, d = B.shape
    idx = cuda.grid(1)
    total = w * h * d
    if idx < total:
        x = idx // (h * d)
        rem = idx - x * h * d
        y = rem // d
        z = rem - y * d
        val = B[x, y, z]
        if val >= INF_U32:
            B[x, y, z] = INF_F32_BITS
        else:
            fval = float32(math.sqrt(float64(val)))
            B[x, y, z] = cuda.libdevice.float_as_int(fval)


@cuda.jit
def gpu_inplace_sqrt_f32(B):
    w, h, d = B.shape
    idx = cuda.grid(1)
    total = w * h * d
    if idx < total:
        x = idx // (h * d)
        rem = idx - x * h * d
        y = rem // d
        z = rem - y * d
        B[x, y, z] = float32(math.sqrt(float64(B[x, y, z])))


############################################
### Utility Functions
############################################

@njit(parallel=True, cache=True)
def inplace_sqrt_uint32(A):
    w, h, d = A.shape
    for i in prange(w):
        for j in range(h):
            for k in range(d):
                v = A[i, j, k]
                if v >= INF_U32:
                    A[i, j, k] = INF_F32_BITS
                else:
                    val = np.float32(math.sqrt(np.float64(v)))
                    A[i, j, k] = val.view(np.uint32)


@njit(parallel=True, cache=True)
def inplace_sqrt_float32(A):
    w, h, d = A.shape
    for i in prange(w):
        for j in range(h):
            for k in range(d):
                A[i, j, k] = np.float32(math.sqrt(np.float64(A[i, j, k])))


@njit(cache=True)
def inplace_sqrt_float32_serial(A):
    w, h, d = A.shape
    for i in range(w):
        for j in range(h):
            for k in range(d):
                A[i, j, k] = np.float32(math.sqrt(np.float64(A[i, j, k])))


def inplace_sqrt(A):
    if A.dtype == np.uint32:
        inplace_sqrt_uint32(A)
    elif A.dtype == np.float32:
        inplace_sqrt_float32(A)
    else:
        logger.error(f"Array must be of type uint32 or float32, was {A.dtype}")


@njit(parallel=True, cache=True)
def as_contiguous(A):
    w, h, d = A.shape
    B = np.empty_like(A)
    for i in prange(w):
        for j in range(h):
            for k in range(d):
                B[i, j, k] = A[i, j, k]
    return B
