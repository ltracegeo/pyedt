import logging
import math
import numpy as np

from numba import cuda, int32, int64, uint32, float32, float64, njit, prange, types
from numba.core import cgutils
from numba.extending import intrinsic
from llvmlite import ir as llvm_ir

logger = logging.getLogger("numba")
logger.setLevel(logging.ERROR)

INF = 2**31 - 1
INF_U32 = np.uint32(INF)
INF_F32 = np.float32(np.inf)
INF_F32_BITS = np.uint32(0x7F800000)
MAX_STEPS = 10**6

_CPU_TILE = 16

# The CPU kernels index arrays with unsigned (np.uint64) values in their hot
# loops: numba checks every signed index for negative wraparound, which costs a
# branch per access and keeps LLVM from vectorizing the loop.


def _prefetch_codegen(context, builder, signature, args):
    aryty = signature.args[0]
    ary = context.make_array(aryty)(context, builder, args[0])
    inds = [context.cast(builder, v, t, types.intp) for v, t in zip(args[1:], signature.args[1:])]
    ptr = cgutils.get_item_pointer(context, builder, aryty, ary, inds, wraparound=False)
    i8p = llvm_ir.IntType(8).as_pointer()
    i32 = llvm_ir.IntType(32)
    fnty = llvm_ir.FunctionType(llvm_ir.VoidType(), [i8p, i32, i32, i32])
    # declare_intrinsic mangles the name for the pointer type of this llvmlite
    # version (llvm.prefetch.p0i8 or llvm.prefetch.p0)
    fn = builder.module.declare_intrinsic("llvm.prefetch", [i8p], fnty)
    # read, high temporal locality, data cache
    builder.call(fn, [builder.bitcast(ptr, i8p), i32(0), i32(3), i32(1)])
    return context.get_dummy_value()


@intrinsic
def _prefetch(typingctx, arr, i, j, k):
    """Hint the CPU to load arr[i, j, k] into cache (llvm.prefetch; no effect on results).

    The block passes copy in short slices (up to 32 values) of rows that are a
    whole image row (y pass) or plane (x pass) apart, a pattern the hardware
    prefetcher does not follow, so they request the rows they will read
    _PREFETCH_ROWS rows ahead. Callers pass in-range indices; the indices are
    not checked here.
    """
    if not (isinstance(arr, types.Array) and arr.ndim == 3):
        return None
    return types.void(arr, i, j, k), _prefetch_codegen


@intrinsic
def _prefetch2(typingctx, arr, i, j):
    """2D version of _prefetch: hint the CPU to load arr[i, j] into cache."""
    if not (isinstance(arr, types.Array) and arr.ndim == 2):
        return None
    return types.void(arr, i, j), _prefetch_codegen


############################################
### CPU 1D Linear Pass 1 (Binary & Multilabel)
############################################

@njit(cache=True)
def _pass1_line_u32(src, dst, n, closed_border):
    un = np.uint64(n)
    one = np.uint64(1)
    if n < 46340:
        inf_d = np.uint32(1048576)
        zero = np.uint32(0)
        uone = np.uint32(1)
        d = zero if closed_border else inf_d
        for k in range(un):
            d = zero if src[k] == 0 else d + uone
            dst[k] = d
        d = zero if closed_border else inf_d
        for kr in range(un):
            k = un - one - kr
            d = zero if src[k] == 0 else d + uone
            m = dst[k]
            if d < m:
                m = d
            dst[k] = INF_U32 if m >= inf_d else m * m
        return
    d_val = 0 if closed_border else -1
    for k in range(un):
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
    for kr in range(un):
        k = un - one - kr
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
    un = np.uint64(n)
    one = np.uint64(1)
    if n < 16777216:
        zero = np.float32(0.0)
        fone = np.float32(1.0)
        d = zero if closed_border else INF_F32
        for k in range(un):
            d = zero if src[k] == 0 else d + fone
            dst[k] = d
        d = zero if closed_border else INF_F32
        for kr in range(un):
            k = un - one - kr
            d = zero if src[k] == 0 else d + fone
            m = dst[k]
            if d < m:
                m = d
            mf = np.float64(m)
            dst[k] = np.float32(s2 * (mf * mf))
        return
    d_val = 0 if closed_border else -1
    for k in range(un):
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
    for kr in range(un):
        k = un - one - kr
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
    un = np.uint64(n)
    one = np.uint64(1)
    for k in range(un):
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

    prev = 0 if closed_border else src[un - one]
    d_val = 0 if closed_border else -1
    for kr in range(un):
        k = un - one - kr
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
    un = np.uint64(n)
    one = np.uint64(1)
    for k in range(un):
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

    prev = 0 if closed_border else src[un - one]
    d_val = 0 if closed_border else -1
    for kr in range(un):
        k = un - one - kr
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
    """Exact O(n) division-free 1D EDT in-place on uint32 squared distances.

    The envelope holds kk parabolas, at v[:kk] with g = f + q^2 in gv[:kk].
    """
    un = np.uint64(n)
    one = np.uint64(1)
    two = np.uint64(2)
    kk = np.uint64(0)
    if left_closed:
        v[0] = np.int32(-1)
        gv[0] = np.int64(1)
        kk = one

    for q in range(un):
        fq = f[q]
        if fq >= INF_U32:
            continue
        qs = np.int64(q)
        gq = np.int64(fq) + qs * qs
        while kk >= two:
            p1 = np.int64(v[kk - two])
            p2 = np.int64(v[kk - one])
            g2 = gv[kk - one]
            if (g2 - gv[kk - two]) * (qs - p2) >= (gq - g2) * (p2 - p1):
                kk -= one
            else:
                break
        v[kk] = np.int32(qs)
        gv[kk] = gq
        kk += one

    if right_closed:
        qs = np.int64(n)
        gq = qs * qs
        while kk >= two:
            p1 = np.int64(v[kk - two])
            p2 = np.int64(v[kk - one])
            g2 = gv[kk - one]
            if (g2 - gv[kk - two]) * (qs - p2) >= (gq - g2) * (p2 - p1):
                kk -= one
            else:
                break
        v[kk] = np.int32(qs)
        gv[kk] = gq
        kk += one

    if kk == 0:
        for q in range(un):
            f[q] = INF_U32
        return

    idx = np.uint64(0)
    last = kk - one
    u = np.int64(v[0])
    gu = gv[0]
    for q in range(un):
        qs = np.int64(q)
        q2 = qs * np.int64(2)
        while idx < last:
            u_next = np.int64(v[idx + one])
            gu_next = gv[idx + one]
            if gu_next - gu <= q2 * (u_next - u):
                idx += one
                u = u_next
                gu = gu_next
            else:
                break
        f[q] = np.uint32(gu - q2 * u + qs * qs)


@njit(cache=True)
def _parabola_1d_f32_inplace(f, v, gv, fv, n, scale, left_closed, right_closed):
    """Exact O(n) division-free 1D EDT in-place on float32 squared distances."""
    s2 = np.float64(scale) * np.float64(scale)
    inv_s2 = 1.0 / s2
    un = np.uint64(n)
    one = np.uint64(1)
    two = np.uint64(2)
    kk = np.uint64(0)
    if left_closed:
        v[0] = np.int32(-1)
        gv[0] = 1.0
        fv[0] = 0.0
        kk = one

    for q in range(un):
        fq = f[q]
        if fq >= INF_F32:
            continue
        fq_f = np.float64(fq)
        qf = np.float64(q)
        gq = fq_f * inv_s2 + qf * qf
        while kk >= two:
            p1 = np.float64(v[kk - two])
            p2 = np.float64(v[kk - one])
            g2 = gv[kk - one]
            if (g2 - gv[kk - two]) * (qf - p2) >= (gq - g2) * (p2 - p1):
                kk -= one
            else:
                break
        v[kk] = np.int32(q)
        gv[kk] = gq
        fv[kk] = fq_f
        kk += one

    if right_closed:
        qf = np.float64(n)
        gq = qf * qf
        while kk >= two:
            p1 = np.float64(v[kk - two])
            p2 = np.float64(v[kk - one])
            g2 = gv[kk - one]
            if (g2 - gv[kk - two]) * (qf - p2) >= (gq - g2) * (p2 - p1):
                kk -= one
            else:
                break
        v[kk] = np.int32(n)
        gv[kk] = gq
        fv[kk] = 0.0
        kk += one

    if kk == 0:
        for q in range(un):
            f[q] = INF_F32
        return

    idx = np.uint64(0)
    last = kk - one
    u = np.float64(v[0])
    gu = gv[0]
    fu = fv[0]
    for q in range(un):
        qf = np.float64(q)
        q2 = 2.0 * qf
        while idx < last:
            u_next = np.float64(v[idx + one])
            gu_next = gv[idx + one]
            if gu_next - gu <= q2 * (u_next - u):
                idx += one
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
    un = np.uint64(n)
    one = np.uint64(1)
    pos = np.uint64(0)
    while pos < un:
        lbl = ref[pos]
        if lbl == 0:
            f[pos] = np.uint32(0)
            pos += one
            continue
        start = pos
        pos += one
        while pos < un and ref[pos] == lbl:
            pos += one
        end = pos
        m = end - start
        left_closed = (start > 0) or closed_border
        right_closed = (end < un) or closed_border
        _parabola_1d_u32_inplace(f[start:end], v, gv, m, left_closed, right_closed)


@njit(cache=True)
def _parabola_1d_multilabel_f32_inplace(f, ref, v, gv, fv, n, scale, closed_border):
    """Exact O(n) 1D multilabel anisotropic EDT in-place."""
    un = np.uint64(n)
    one = np.uint64(1)
    pos = np.uint64(0)
    while pos < un:
        lbl = ref[pos]
        if lbl == 0:
            f[pos] = np.float32(0.0)
            pos += one
            continue
        start = pos
        pos += one
        while pos < un and ref[pos] == lbl:
            pos += one
        end = pos
        m = end - start
        left_closed = (start > 0) or closed_border
        right_closed = (end < un) or closed_border
        _parabola_1d_f32_inplace(f[start:end], v, gv, fv, m, scale, left_closed, right_closed)


############################################
### CPU Block Solvers: SIMD offset sweep with envelope fallback
############################################
#
# The second and third passes copy blocks of up to _SWEEP_TZ parallel lines into
# an (n, tz) buffer Fb, with the lines as columns, and solve each column in one
# of two ways:
#  - sweep: D[q] = min(F[q], F[q - r] + r^2, F[q + r] + r^2) for r = 1, 2, ...
#    until r^2 reaches the largest D of the swept columns, done per strip of
#    _SWEEP_STRIP rows. This is exact, since no sample p with (q - p)^2 >= D[q]
#    can lower D[q]. A strip is contiguous in the block, so each offset is one
#    long SIMD loop over all its rows and columns. It wins on fragmented
#    images with short distances, where the envelope's data-dependent branches
#    mispredict on most samples. (It takes the smallest of the float32-rounded
#    candidates, so in near-ties anisotropic results can differ from the
#    envelope's by one ulp.)
#    A strip stops at offset _SWEEP_R: its columns still above r^2 there have
#    long distances (the sweep would need many offsets) and move to the envelope.
#  - envelope: the O(n) lower-envelope scan on the transposed block, for those
#    columns and for columns with few zero/non-zero transitions (smooth lines,
#    where the envelope's branches are predictable and it is fast).
# All-zero columns are already solved. The block's result ends up in D, or in
# T (transposed) when no column was swept.

_SWEEP_TZ = 32            # columns per block
_SWEEP_R = 64             # largest sweep offset; columns not done by then use the envelope
_SWEEP_TD = 128           # sweep only columns with at least n / _SWEEP_TD zero/non-zero transitions
_SWEEP_STRIP = 32         # rows per cache-resident sweep strip
_SWEEP_LONG_LINE = 2048   # lines longer than this use half-width blocks
_CHUNKS_PER_THREAD = 8    # work chunks per thread, for load balance
_PREFETCH_ROWS = 8        # rows ahead to prefetch when copying a block in

_BLOCK_ZERO = 0       # every value in the block is zero: nothing to write back
_BLOCK_IN_D = 1       # result is in D[:n, :tk]
_BLOCK_IN_T = 2       # result is in T[:tk, :n]


@njit(cache=True)
def _block_tz(n, n_cols, nt):
    """Block width for lines of length n spread over n_cols columns.

    _SWEEP_TZ, halved for long lines so a block's buffers stay in L2, and
    halved while there are too few blocks to keep nt threads busy.
    """
    tz = _SWEEP_TZ
    if n > _SWEEP_LONG_LINE:
        tz //= 2
    while tz > 8 and (n_cols + tz - 1) // tz < 2 * nt:
        tz //= 2
    return tz


@njit(cache=True)
def _sqrt_bits_u32(x):
    if x >= INF_U32:
        return INF_F32_BITS
    return np.float32(math.sqrt(np.float64(x))).view(np.uint32)


@njit(cache=True)
def _sweep_u32(Fb, D, n, tk, closed_border, mode):
    """Offset sweep of Fb into D for the columns with mode 1; D is 0 in the other columns.

    Fb and D are C-contiguous (n, tz) blocks, and mode holds tz values (0 in
    the padding columns tk..tz-1, whose Fb must be 0). Rows go in strips of
    _SWEEP_STRIP that stay in cache. A strip is one contiguous run of
    rows * tz values and an offset of r rows is r * tz values, so each offset
    is one long SIMD loop, which also takes the strip's largest D: the strip
    ends when r^2 reaches it. Only mode-1 columns are nonzero, so that is
    their largest value. A strip stops at offset _SWEEP_R at the latest; its
    columns still above r^2 then are set to mode 2 (envelope). Returns how
    many columns were set to mode 2.
    """
    un = np.uint64(n)
    utz = np.uint64(Fb.shape[1])
    utk = np.uint64(tk)
    r_cap = np.uint64(_SWEEP_R)
    one = np.uint64(1)
    zero = np.uint32(0)
    Ff = Fb.reshape(-1)
    Df = D.reshape(-1)
    n_moved = 0
    for j0 in range(np.uint64(0), un, np.uint64(_SWEEP_STRIP)):
        j1 = min(un, j0 + np.uint64(_SWEEP_STRIP))
        mx = zero
        for j in range(j0, j1):
            wall = INF_U32
            if closed_border:
                lw = min(j + one, un - j)
                wall = np.uint32(lw * lw)
            for t in range(utz):
                D[j, t] = min(Fb[j, t], wall) if mode[t] == 1 else zero
        for i in range(j0 * utz, j1 * utz):
            mx = max(mx, Df[i])

        r = one
        while r < un and r * r < mx and r <= r_cap:
            r2 = np.uint32(r * r)
            rt = r * utz
            j_lo = max(j0, r)
            j_hi = min(j1, un - r)
            mx = zero
            if j_lo < j_hi:
                # rows j0..j_lo-1 have only j + r, rows j_hi..j1-1 only j - r
                for i in range(j0 * utz, j_lo * utz):
                    val = min(Df[i], np.uint32(Ff[i + rt] + r2))
                    Df[i] = val
                    mx = max(mx, val)
                for i in range(j_lo * utz, j_hi * utz):
                    val = min(Df[i], np.uint32(min(Ff[i - rt], Ff[i + rt]) + r2))
                    Df[i] = val
                    mx = max(mx, val)
                for i in range(j_hi * utz, j1 * utz):
                    val = min(Df[i], np.uint32(Ff[i - rt] + r2))
                    Df[i] = val
                    mx = max(mx, val)
            else:
                for i in range(max(j0, r) * utz, j1 * utz):
                    Df[i] = min(Df[i], np.uint32(Ff[i - rt] + r2))
                for i in range(j0 * utz, min(j1, un - r) * utz):
                    Df[i] = min(Df[i], np.uint32(Ff[i + rt] + r2))
                for i in range(j0 * utz, j1 * utz):
                    mx = max(mx, Df[i])
            r += one

        if r > r_cap and r < un:
            # Offsets 1..r-1 applied: D[j, t] <= r^2 is exact, larger values are not.
            lim = np.uint32(r * r)
            for t in range(utk):
                if mode[t] == 1:
                    for j in range(j0, j1):
                        if D[j, t] > lim:
                            mode[t] = 2
                            n_moved += 1
                            break
    return n_moved


@njit(cache=True)
def _sweep_f32(Fb, D, n, tk, closed_border, s2, mode):
    """float32 version of _sweep_u32; s2 is the squared sample spacing.

    D only holds values >= 0 (or +inf), whose float32 bit patterns with the
    sign bit cleared (so a -0.0 counts as 0) sort like the values, so the
    strip maximum is taken over those bits as uint32: an integer max
    reduction vectorizes, a float one does not.
    """
    un = np.uint64(n)
    utz = np.uint64(Fb.shape[1])
    utk = np.uint64(tk)
    r_cap = np.uint64(_SWEEP_R)
    one = np.uint64(1)
    fzero = np.float32(0.0)
    zbits = np.uint32(0)
    absmask = np.uint32(0x7FFFFFFF)
    Ff = Fb.reshape(-1)
    Df = D.reshape(-1)
    n_moved = 0
    for j0 in range(np.uint64(0), un, np.uint64(_SWEEP_STRIP)):
        j1 = min(un, j0 + np.uint64(_SWEEP_STRIP))
        for j in range(j0, j1):
            wall = INF_F32
            if closed_border:
                lw = np.float64(min(j + one, un - j))
                wall = np.float32(s2 * (lw * lw))
            for t in range(utz):
                D[j, t] = min(Fb[j, t], wall) if mode[t] == 1.0 else fzero
        mxb = zbits
        for i in range(j0 * utz, j1 * utz):
            mxb = max(mxb, np.uint32(np.float32(Df[i]).view(np.uint32) & absmask))
        mx = np.uint32(mxb).view(np.float32)

        r = one
        while r < un and s2 * (np.float64(r) * np.float64(r)) < mx and r <= r_cap:
            r2 = np.float32(s2 * (np.float64(r) * np.float64(r)))
            rt = r * utz
            j_lo = max(j0, r)
            j_hi = min(j1, un - r)
            mxb = zbits
            if j_lo < j_hi:
                for i in range(j0 * utz, j_lo * utz):
                    val = min(Df[i], Ff[i + rt] + r2)
                    Df[i] = val
                    mxb = max(mxb, np.uint32(np.float32(val).view(np.uint32) & absmask))
                for i in range(j_lo * utz, j_hi * utz):
                    val = min(Df[i], min(Ff[i - rt], Ff[i + rt]) + r2)
                    Df[i] = val
                    mxb = max(mxb, np.uint32(np.float32(val).view(np.uint32) & absmask))
                for i in range(j_hi * utz, j1 * utz):
                    val = min(Df[i], Ff[i - rt] + r2)
                    Df[i] = val
                    mxb = max(mxb, np.uint32(np.float32(val).view(np.uint32) & absmask))
            else:
                for i in range(max(j0, r) * utz, j1 * utz):
                    Df[i] = min(Df[i], Ff[i - rt] + r2)
                for i in range(j0 * utz, min(j1, un - r) * utz):
                    Df[i] = min(Df[i], Ff[i + rt] + r2)
                for i in range(j0 * utz, j1 * utz):
                    mxb = max(mxb, np.uint32(np.float32(Df[i]).view(np.uint32) & absmask))
            mx = np.uint32(mxb).view(np.float32)
            r += one

        if r > r_cap and r < un:
            # Offsets 1..r-1 applied: D[j, t] <= s2 * r^2 is exact, larger values are not.
            lim = s2 * (np.float64(r) * np.float64(r))
            for t in range(utk):
                if mode[t] == 1.0:
                    for j in range(j0, j1):
                        if D[j, t] > lim:
                            mode[t] = 2.0
                            n_moved += 1
                            break
    return n_moved


@njit(cache=True)
def _solve_block_u32(Fb, D, T, n, tk, closed_border, v, gv, st, do_sqrt):
    """Exact 1D squared EDT along axis 0 of Fb[:n, :tk] (uint32).

    Fb, D and T are C-contiguous; Fb's columns tk.. are padding (set to 0
    here). st is a (4, >= Fb.shape[1]) uint32 workspace. Returns _BLOCK_ZERO,
    _BLOCK_IN_D or _BLOCK_IN_T. With do_sqrt the result holds the float32 bits
    of the roots.
    """
    un = np.uint64(n)
    utk = np.uint64(tk)
    cmax = st[0]
    trans = st[1]
    zprev = st[2]
    mode = st[3]
    for t in range(utk):
        cmax[t] = np.uint32(0)
        trans[t] = np.uint32(0)
        zprev[t] = np.uint32(0)
    for j in range(un):
        for t in range(utk):
            val = Fb[j, t]
            cmax[t] = max(cmax[t], val)
            z = np.uint32(1) if val == 0 else np.uint32(0)
            trans[t] = np.uint32(trans[t] + (z ^ zprev[t]))
            zprev[t] = z

    n_sweep = 0
    n_env = 0
    bmax = np.uint32(0)
    for t in range(utk):
        c = cmax[t]
        bmax = max(bmax, c)
        if c == 0:
            mode[t] = 0
        elif np.int64(trans[t]) * _SWEEP_TD >= n:
            mode[t] = 1
            n_sweep += 1
        else:
            mode[t] = 2
            n_env += 1
    if n_sweep == 0 and n_env == 0:
        return _BLOCK_ZERO

    if n_sweep == 0:
        for j in range(un):
            for t in range(utk):
                T[t, j] = Fb[j, t]
        for t in range(utk):
            if mode[t] == 2:
                row = T[t]
                _parabola_1d_u32_inplace(row, v, gv, n, closed_border, closed_border)
                if do_sqrt:
                    if cmax[t] < np.uint32(16777216):
                        for j in range(un):
                            row[j] = np.float32(np.sqrt(np.float32(row[j]))).view(np.uint32)
                    else:
                        for j in range(un):
                            row[j] = _sqrt_bits_u32(row[j])
        return _BLOCK_IN_T

    utz = np.uint64(Fb.shape[1])
    if utk < utz:
        for t in range(utk, utz):
            mode[t] = 0
        for j in range(un):
            for t in range(utk, utz):
                Fb[j, t] = 0
    n_env += _sweep_u32(Fb, D, n, tk, closed_border, mode)
    if n_env > 0:
        for j in range(un):
            for t in range(utk):
                T[t, j] = Fb[j, t]
        for t in range(utk):
            if mode[t] == 2:
                _parabola_1d_u32_inplace(T[t], v, gv, n, closed_border, closed_border)
        for j in range(un):
            for t in range(utk):
                if mode[t] == 2:
                    D[j, t] = T[t, j]
    if do_sqrt:
        if bmax < np.uint32(16777216):
            for j in range(un):
                for t in range(utk):
                    D[j, t] = np.float32(np.sqrt(np.float32(D[j, t]))).view(np.uint32)
        else:
            for j in range(un):
                for t in range(utk):
                    D[j, t] = _sqrt_bits_u32(D[j, t])
    return _BLOCK_IN_D


@njit(cache=True)
def _solve_block_f32(Fb, D, T, n, tk, closed_border, scale, v, gv, fv, st, do_sqrt):
    """Exact 1D squared EDT along axis 0 of Fb[:n, :tk] (float32, sample spacing scale).

    Fb, D and T are C-contiguous; Fb's columns tk.. are padding (set to 0
    here). st is a (3, >= Fb.shape[1]) float32 workspace. Returns _BLOCK_ZERO,
    _BLOCK_IN_D or _BLOCK_IN_T. With do_sqrt the result holds the roots.
    """
    un = np.uint64(n)
    utk = np.uint64(tk)
    cmax = st[0]
    trans = st[1]
    zprev = st[2]
    for t in range(utk):
        cmax[t] = np.float32(0.0)
        trans[t] = np.float32(0.0)
        zprev[t] = np.float32(0.0)
    for j in range(un):
        for t in range(utk):
            val = Fb[j, t]
            cmax[t] = max(cmax[t], val)
            z = np.float32(1.0) if val == 0.0 else np.float32(0.0)
            trans[t] += abs(z - zprev[t])
            zprev[t] = z

    s2 = np.float64(scale) * np.float64(scale)
    n_sweep = 0
    n_env = 0
    mode = zprev
    for t in range(utk):
        c = np.float64(cmax[t])
        if c == 0.0:
            mode[t] = 0.0
        elif np.float64(trans[t]) * _SWEEP_TD >= n:
            mode[t] = 1.0
            n_sweep += 1
        else:
            mode[t] = 2.0
            n_env += 1
    if n_sweep == 0 and n_env == 0:
        return _BLOCK_ZERO

    if n_sweep == 0:
        for j in range(un):
            for t in range(utk):
                T[t, j] = Fb[j, t]
        for t in range(utk):
            if mode[t] == 2.0:
                row = T[t]
                _parabola_1d_f32_inplace(row, v, gv, fv, n, scale, closed_border, closed_border)
                if do_sqrt:
                    for j in range(un):
                        row[j] = np.float32(np.sqrt(row[j]))
        return _BLOCK_IN_T

    utz = np.uint64(Fb.shape[1])
    if utk < utz:
        for t in range(utk, utz):
            mode[t] = 0.0
        for j in range(un):
            for t in range(utk, utz):
                Fb[j, t] = 0.0
    n_env += _sweep_f32(Fb, D, n, tk, closed_border, s2, mode)
    if n_env > 0:
        for j in range(un):
            for t in range(utk):
                T[t, j] = Fb[j, t]
        for t in range(utk):
            if mode[t] == 2.0:
                _parabola_1d_f32_inplace(T[t], v, gv, fv, n, scale, closed_border, closed_border)
        for j in range(un):
            for t in range(utk):
                if mode[t] == 2.0:
                    D[j, t] = T[t, j]
    if do_sqrt:
        for j in range(un):
            for t in range(utk):
                D[j, t] = np.float32(np.sqrt(D[j, t]))
    return _BLOCK_IN_D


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
def _cpu_3d_pass_zy_u32(A, B, closed_border, do_sqrt, nt):
    """Fused Pass Z + Pass Y per slice i: keeps B[i] hot in L2/L3 cache between passes."""
    w, h, d = A.shape
    TZ = _block_tz(h, d, 1)
    uh = np.uint64(h)
    ud = np.uint64(d)
    uTZ = np.uint64(TZ)
    n_chunks = min(nt * _CHUNKS_PER_THREAD, w)
    if n_chunks < 1:
        n_chunks = 1
    for c in prange(n_chunks):
        i_start = (c * w) // n_chunks
        i_end = ((c + 1) * w) // n_chunks
        Fb = np.empty((h, TZ), dtype=np.uint32)
        D = np.empty((h, TZ), dtype=np.uint32)
        T = np.empty((TZ, h), dtype=np.uint32)
        v = np.empty(h + 2, dtype=np.int32)
        gv = np.empty(h + 2, dtype=np.int64)
        st = np.empty((4, TZ), dtype=np.uint32)
        for i in range(i_start, i_end):
            ui = np.uint64(i)
            for j in range(h):
                _pass1_line_u32(A[i, j], B[i, j], d, closed_border)
            for k0 in range(np.uint64(0), ud, uTZ):
                utk = min(uTZ, ud - k0)
                tk = int(utk)
                for q in range(uh):
                    if q + np.uint64(_PREFETCH_ROWS) < uh:
                        _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), k0)
                        _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), k0 + (utk >> np.uint64(1)))
                        _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), k0 + utk - np.uint64(1))
                    for t in range(utk):
                        Fb[q, t] = B[ui, q, k0 + t]
                res = _solve_block_u32(Fb, D, T, h, tk, closed_border, v, gv, st, do_sqrt)
                if res == _BLOCK_IN_D:
                    for q in range(uh):
                        for t in range(utk):
                            B[ui, q, k0 + t] = D[q, t]
                elif res == _BLOCK_IN_T:
                    for q in range(uh):
                        for t in range(utk):
                            B[ui, q, k0 + t] = T[t, q]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_y_u32(B, closed_border, do_sqrt, nt):
    w, h, d = B.shape
    TZ = _block_tz(h, w * d, nt)
    n_kb = (d + TZ - 1) // TZ
    n_units = w * n_kb
    n_chunks = min(nt * _CHUNKS_PER_THREAD, n_units)
    if n_chunks < 1:
        n_chunks = 1
    for c in prange(n_chunks):
        u_start = (c * n_units) // n_chunks
        u_end = ((c + 1) * n_units) // n_chunks
        Fb = np.empty((h, TZ), dtype=np.uint32)
        D = np.empty((h, TZ), dtype=np.uint32)
        T = np.empty((TZ, h), dtype=np.uint32)
        v = np.empty(h + 2, dtype=np.int32)
        gv = np.empty(h + 2, dtype=np.int64)
        un = np.uint64(h)
        st = np.empty((4, TZ), dtype=np.uint32)
        for u in range(u_start, u_end):
            i = u // n_kb
            k0 = (u - i * n_kb) * TZ
            tk = min(TZ, d - k0)
            ui = np.uint64(i)
            uk0 = np.uint64(k0)
            utk = np.uint64(tk)
            for q in range(un):
                if q + np.uint64(_PREFETCH_ROWS) < un:
                    _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), uk0)
                    _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), uk0 + (utk >> np.uint64(1)))
                    _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), uk0 + utk - np.uint64(1))
                for t in range(utk):
                    Fb[q, t] = B[ui, q, uk0 + t]
            res = _solve_block_u32(Fb, D, T, h, tk, closed_border, v, gv, st, do_sqrt)
            if res == _BLOCK_IN_D:
                for q in range(un):
                    for t in range(utk):
                        B[ui, q, uk0 + t] = D[q, t]
            elif res == _BLOCK_IN_T:
                for q in range(un):
                    for t in range(utk):
                        B[ui, q, uk0 + t] = T[t, q]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_x_u32(B, closed_border, do_sqrt, nt):
    w, h, d = B.shape
    TZ = _block_tz(w, h * d, nt)
    n_kb = (d + TZ - 1) // TZ
    n_units = h * n_kb
    n_chunks = min(nt * _CHUNKS_PER_THREAD, n_units)
    if n_chunks < 1:
        n_chunks = 1
    for c in prange(n_chunks):
        u_start = (c * n_units) // n_chunks
        u_end = ((c + 1) * n_units) // n_chunks
        Fb = np.empty((w, TZ), dtype=np.uint32)
        D = np.empty((w, TZ), dtype=np.uint32)
        T = np.empty((TZ, w), dtype=np.uint32)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.int64)
        un = np.uint64(w)
        st = np.empty((4, TZ), dtype=np.uint32)
        for u in range(u_start, u_end):
            j = u // n_kb
            k0 = (u - j * n_kb) * TZ
            tk = min(TZ, d - k0)
            uj = np.uint64(j)
            uk0 = np.uint64(k0)
            utk = np.uint64(tk)
            for q in range(un):
                if q + np.uint64(_PREFETCH_ROWS) < un:
                    _prefetch(B, q + np.uint64(_PREFETCH_ROWS), uj, uk0)
                    _prefetch(B, q + np.uint64(_PREFETCH_ROWS), uj, uk0 + (utk >> np.uint64(1)))
                    _prefetch(B, q + np.uint64(_PREFETCH_ROWS), uj, uk0 + utk - np.uint64(1))
                for t in range(utk):
                    Fb[q, t] = B[q, uj, uk0 + t]
            res = _solve_block_u32(Fb, D, T, w, tk, closed_border, v, gv, st, do_sqrt)
            if res == _BLOCK_IN_D:
                for q in range(un):
                    for t in range(utk):
                        B[q, uj, uk0 + t] = D[q, t]
            elif res == _BLOCK_IN_T:
                for q in range(un):
                    for t in range(utk):
                        B[q, uj, uk0 + t] = T[t, q]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_y_multilabel_u32(B, A, closed_border, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    uw, uh, ud, UT = np.uint64(w), np.uint64(h), np.uint64(d), np.uint64(TILE)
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
        for i in range(np.uint64(i_start), np.uint64(i_end)):
            for k0 in range(np.uint64(0), ud, UT):
                tk = min(UT, ud - k0)
                for j in range(uh):
                    for t in range(tk):
                        buf[t, j] = B[i, j, k0 + t]
                        rbuf[t, j] = A[i, j, k0 + t]
                for t in range(tk):
                    _parabola_1d_multilabel_u32_inplace(buf[t], rbuf[t], v, gv, h, closed_border)
                    if do_sqrt:
                        if h > 0 and buf[t, 0] == INF_U32:
                            for j in range(uh):
                                buf[t, j] = INF_F32_BITS
                        else:
                            for j in range(uh):
                                val_f = np.float32(math.sqrt(np.float64(buf[t, j])))
                                buf[t, j] = val_f.view(np.uint32)
                for j in range(uh):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf[t, j]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_x_multilabel_u32(B, A, closed_border, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    uw, uh, ud, UT = np.uint64(w), np.uint64(h), np.uint64(d), np.uint64(TILE)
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
        for j in range(np.uint64(j_start), np.uint64(j_end)):
            for k0 in range(np.uint64(0), ud, UT):
                tk = min(UT, ud - k0)
                for i in range(uw):
                    for t in range(tk):
                        buf[t, i] = B[i, j, k0 + t]
                        rbuf[t, i] = A[i, j, k0 + t]
                for t in range(tk):
                    _parabola_1d_multilabel_u32_inplace(buf[t], rbuf[t], v, gv, w, closed_border)
                    if do_sqrt:
                        if w > 0 and buf[t, 0] == INF_U32:
                            for i in range(uw):
                                buf[t, i] = INF_F32_BITS
                        else:
                            for i in range(uw):
                                val_f = np.float32(math.sqrt(np.float64(buf[t, i])))
                                buf[t, i] = val_f.view(np.uint32)
                for i in range(uw):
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
def _cpu_3d_pass_zy_f32(A, B, closed_border, sz, sy, do_sqrt, nt):
    """Fused Pass Z + Pass Y per slice i for anisotropic float32."""
    w, h, d = A.shape
    TZ = _block_tz(h, d, 1)
    uh = np.uint64(h)
    ud = np.uint64(d)
    uTZ = np.uint64(TZ)
    n_chunks = min(nt * _CHUNKS_PER_THREAD, w)
    if n_chunks < 1:
        n_chunks = 1
    for c in prange(n_chunks):
        i_start = (c * w) // n_chunks
        i_end = ((c + 1) * w) // n_chunks
        Fb = np.empty((h, TZ), dtype=np.float32)
        D = np.empty((h, TZ), dtype=np.float32)
        T = np.empty((TZ, h), dtype=np.float32)
        v = np.empty(h + 2, dtype=np.int32)
        gv = np.empty(h + 2, dtype=np.float64)
        fv = np.empty(h + 2, dtype=np.float64)
        st = np.empty((3, TZ), dtype=np.float32)
        for i in range(i_start, i_end):
            ui = np.uint64(i)
            for j in range(h):
                _pass1_line_f32(A[i, j], B[i, j], d, closed_border, sz)
            for k0 in range(np.uint64(0), ud, uTZ):
                utk = min(uTZ, ud - k0)
                tk = int(utk)
                for q in range(uh):
                    if q + np.uint64(_PREFETCH_ROWS) < uh:
                        _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), k0)
                        _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), k0 + (utk >> np.uint64(1)))
                        _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), k0 + utk - np.uint64(1))
                    for t in range(utk):
                        Fb[q, t] = B[ui, q, k0 + t]
                res = _solve_block_f32(Fb, D, T, h, tk, closed_border, sy, v, gv, fv, st, do_sqrt)
                if res == _BLOCK_IN_D:
                    for q in range(uh):
                        for t in range(utk):
                            B[ui, q, k0 + t] = D[q, t]
                elif res == _BLOCK_IN_T:
                    for q in range(uh):
                        for t in range(utk):
                            B[ui, q, k0 + t] = T[t, q]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_y_f32(B, closed_border, scale, do_sqrt, nt):
    w, h, d = B.shape
    TZ = _block_tz(h, w * d, nt)
    n_kb = (d + TZ - 1) // TZ
    n_units = w * n_kb
    n_chunks = min(nt * _CHUNKS_PER_THREAD, n_units)
    if n_chunks < 1:
        n_chunks = 1
    for c in prange(n_chunks):
        u_start = (c * n_units) // n_chunks
        u_end = ((c + 1) * n_units) // n_chunks
        Fb = np.empty((h, TZ), dtype=np.float32)
        D = np.empty((h, TZ), dtype=np.float32)
        T = np.empty((TZ, h), dtype=np.float32)
        v = np.empty(h + 2, dtype=np.int32)
        gv = np.empty(h + 2, dtype=np.float64)
        fv = np.empty(h + 2, dtype=np.float64)
        un = np.uint64(h)
        st = np.empty((3, TZ), dtype=np.float32)
        for u in range(u_start, u_end):
            i = u // n_kb
            k0 = (u - i * n_kb) * TZ
            tk = min(TZ, d - k0)
            ui = np.uint64(i)
            uk0 = np.uint64(k0)
            utk = np.uint64(tk)
            for q in range(un):
                if q + np.uint64(_PREFETCH_ROWS) < un:
                    _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), uk0)
                    _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), uk0 + (utk >> np.uint64(1)))
                    _prefetch(B, ui, q + np.uint64(_PREFETCH_ROWS), uk0 + utk - np.uint64(1))
                for t in range(utk):
                    Fb[q, t] = B[ui, q, uk0 + t]
            res = _solve_block_f32(Fb, D, T, h, tk, closed_border, scale, v, gv, fv, st, do_sqrt)
            if res == _BLOCK_IN_D:
                for q in range(un):
                    for t in range(utk):
                        B[ui, q, uk0 + t] = D[q, t]
            elif res == _BLOCK_IN_T:
                for q in range(un):
                    for t in range(utk):
                        B[ui, q, uk0 + t] = T[t, q]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_x_f32(B, closed_border, scale, do_sqrt, nt):
    w, h, d = B.shape
    TZ = _block_tz(w, h * d, nt)
    n_kb = (d + TZ - 1) // TZ
    n_units = h * n_kb
    n_chunks = min(nt * _CHUNKS_PER_THREAD, n_units)
    if n_chunks < 1:
        n_chunks = 1
    for c in prange(n_chunks):
        u_start = (c * n_units) // n_chunks
        u_end = ((c + 1) * n_units) // n_chunks
        Fb = np.empty((w, TZ), dtype=np.float32)
        D = np.empty((w, TZ), dtype=np.float32)
        T = np.empty((TZ, w), dtype=np.float32)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.float64)
        fv = np.empty(w + 2, dtype=np.float64)
        un = np.uint64(w)
        st = np.empty((3, TZ), dtype=np.float32)
        for u in range(u_start, u_end):
            j = u // n_kb
            k0 = (u - j * n_kb) * TZ
            tk = min(TZ, d - k0)
            uj = np.uint64(j)
            uk0 = np.uint64(k0)
            utk = np.uint64(tk)
            for q in range(un):
                if q + np.uint64(_PREFETCH_ROWS) < un:
                    _prefetch(B, q + np.uint64(_PREFETCH_ROWS), uj, uk0)
                    _prefetch(B, q + np.uint64(_PREFETCH_ROWS), uj, uk0 + (utk >> np.uint64(1)))
                    _prefetch(B, q + np.uint64(_PREFETCH_ROWS), uj, uk0 + utk - np.uint64(1))
                for t in range(utk):
                    Fb[q, t] = B[q, uj, uk0 + t]
            res = _solve_block_f32(Fb, D, T, w, tk, closed_border, scale, v, gv, fv, st, do_sqrt)
            if res == _BLOCK_IN_D:
                for q in range(un):
                    for t in range(utk):
                        B[q, uj, uk0 + t] = D[q, t]
            elif res == _BLOCK_IN_T:
                for q in range(un):
                    for t in range(utk):
                        B[q, uj, uk0 + t] = T[t, q]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_y_multilabel_f32(B, A, closed_border, scale, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    uw, uh, ud, UT = np.uint64(w), np.uint64(h), np.uint64(d), np.uint64(TILE)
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
        for i in range(np.uint64(i_start), np.uint64(i_end)):
            for k0 in range(np.uint64(0), ud, UT):
                tk = min(UT, ud - k0)
                for j in range(uh):
                    for t in range(tk):
                        buf[t, j] = B[i, j, k0 + t]
                        rbuf[t, j] = A[i, j, k0 + t]
                for t in range(tk):
                    _parabola_1d_multilabel_f32_inplace(buf[t], rbuf[t], v, gv, fv, h, scale, closed_border)
                    if do_sqrt:
                        for j in range(uh):
                            buf[t, j] = np.float32(math.sqrt(np.float64(buf[t, j])))
                for j in range(uh):
                    for t in range(tk):
                        B[i, j, k0 + t] = buf[t, j]


@njit(parallel=True, cache=True)
def _cpu_3d_pass_x_multilabel_f32(B, A, closed_border, scale, do_sqrt, nt):
    w, h, d = B.shape
    TILE = _CPU_TILE
    uw, uh, ud, UT = np.uint64(w), np.uint64(h), np.uint64(d), np.uint64(TILE)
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
        for j in range(np.uint64(j_start), np.uint64(j_end)):
            for k0 in range(np.uint64(0), ud, UT):
                tk = min(UT, ud - k0)
                for i in range(uw):
                    for t in range(tk):
                        buf[t, i] = B[i, j, k0 + t]
                        rbuf[t, i] = A[i, j, k0 + t]
                for t in range(tk):
                    _parabola_1d_multilabel_f32_inplace(buf[t], rbuf[t], v, gv, fv, w, scale, closed_border)
                    if do_sqrt:
                        for i in range(uw):
                            buf[t, i] = np.float32(math.sqrt(np.float64(buf[t, i])))
                for i in range(uw):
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
    TZ = _block_tz(w, h, nt)
    n_units = (h + TZ - 1) // TZ
    n_chunks = min(nt * _CHUNKS_PER_THREAD, n_units)
    if n_chunks < 1:
        n_chunks = 1
    for c in prange(n_chunks):
        u_start = (c * n_units) // n_chunks
        u_end = ((c + 1) * n_units) // n_chunks
        Fb = np.empty((w, TZ), dtype=np.uint32)
        D = np.empty((w, TZ), dtype=np.uint32)
        T = np.empty((TZ, w), dtype=np.uint32)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.int64)
        un = np.uint64(w)
        st = np.empty((4, TZ), dtype=np.uint32)
        for u in range(u_start, u_end):
            j0 = u * TZ
            tk = min(TZ, h - j0)
            uj0 = np.uint64(j0)
            utk = np.uint64(tk)
            for q in range(un):
                if q + np.uint64(_PREFETCH_ROWS) < un:
                    _prefetch2(B, q + np.uint64(_PREFETCH_ROWS), uj0)
                    _prefetch2(B, q + np.uint64(_PREFETCH_ROWS), uj0 + (utk >> np.uint64(1)))
                    _prefetch2(B, q + np.uint64(_PREFETCH_ROWS), uj0 + utk - np.uint64(1))
                for t in range(utk):
                    Fb[q, t] = B[q, uj0 + t]
            res = _solve_block_u32(Fb, D, T, w, tk, closed_border, v, gv, st, do_sqrt)
            if res == _BLOCK_IN_D:
                for q in range(un):
                    for t in range(utk):
                        B[q, uj0 + t] = D[q, t]
            elif res == _BLOCK_IN_T:
                for q in range(un):
                    for t in range(utk):
                        B[q, uj0 + t] = T[t, q]


@njit(parallel=True, cache=True)
def _cpu_2d_pass_x_multilabel_u32(B, A, closed_border, do_sqrt, nt):
    w, h = B.shape
    TILE = _CPU_TILE
    uw, uh, UT = np.uint64(w), np.uint64(h), np.uint64(TILE)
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
        for tb in range(np.uint64(t_start), np.uint64(t_end)):
            j0 = tb * UT
            tj = min(UT, uh - j0)
            for i in range(uw):
                for t in range(tj):
                    buf[t, i] = B[i, j0 + t]
                    rbuf[t, i] = A[i, j0 + t]
            for t in range(tj):
                _parabola_1d_multilabel_u32_inplace(buf[t], rbuf[t], v, gv, w, closed_border)
                if do_sqrt:
                    if w > 0 and buf[t, 0] == INF_U32:
                        for i in range(uw):
                            buf[t, i] = INF_F32_BITS
                    else:
                        for i in range(uw):
                            val_f = np.float32(math.sqrt(np.float64(buf[t, i])))
                            buf[t, i] = val_f.view(np.uint32)
            for i in range(uw):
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
    TZ = _block_tz(w, h, nt)
    n_units = (h + TZ - 1) // TZ
    n_chunks = min(nt * _CHUNKS_PER_THREAD, n_units)
    if n_chunks < 1:
        n_chunks = 1
    for c in prange(n_chunks):
        u_start = (c * n_units) // n_chunks
        u_end = ((c + 1) * n_units) // n_chunks
        Fb = np.empty((w, TZ), dtype=np.float32)
        D = np.empty((w, TZ), dtype=np.float32)
        T = np.empty((TZ, w), dtype=np.float32)
        v = np.empty(w + 2, dtype=np.int32)
        gv = np.empty(w + 2, dtype=np.float64)
        fv = np.empty(w + 2, dtype=np.float64)
        un = np.uint64(w)
        st = np.empty((3, TZ), dtype=np.float32)
        for u in range(u_start, u_end):
            j0 = u * TZ
            tk = min(TZ, h - j0)
            uj0 = np.uint64(j0)
            utk = np.uint64(tk)
            for q in range(un):
                if q + np.uint64(_PREFETCH_ROWS) < un:
                    _prefetch2(B, q + np.uint64(_PREFETCH_ROWS), uj0)
                    _prefetch2(B, q + np.uint64(_PREFETCH_ROWS), uj0 + (utk >> np.uint64(1)))
                    _prefetch2(B, q + np.uint64(_PREFETCH_ROWS), uj0 + utk - np.uint64(1))
                for t in range(utk):
                    Fb[q, t] = B[q, uj0 + t]
            res = _solve_block_f32(Fb, D, T, w, tk, closed_border, scale, v, gv, fv, st, do_sqrt)
            if res == _BLOCK_IN_D:
                for q in range(un):
                    for t in range(utk):
                        B[q, uj0 + t] = D[q, t]
            elif res == _BLOCK_IN_T:
                for q in range(un):
                    for t in range(utk):
                        B[q, uj0 + t] = T[t, q]


@njit(parallel=True, cache=True)
def _cpu_2d_pass_x_multilabel_f32(B, A, closed_border, scale, do_sqrt, nt):
    w, h = B.shape
    TILE = _CPU_TILE
    uw, uh, UT = np.uint64(w), np.uint64(h), np.uint64(TILE)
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
        for tb in range(np.uint64(t_start), np.uint64(t_end)):
            j0 = tb * UT
            tj = min(UT, uh - j0)
            for i in range(uw):
                for t in range(tj):
                    buf[t, i] = B[i, j0 + t]
                    rbuf[t, i] = A[i, j0 + t]
            for t in range(tj):
                _parabola_1d_multilabel_f32_inplace(buf[t], rbuf[t], v, gv, fv, w, scale, closed_border)
                if do_sqrt:
                    for i in range(uw):
                        buf[t, i] = np.float32(math.sqrt(np.float64(buf[t, i])))
            for i in range(uw):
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
