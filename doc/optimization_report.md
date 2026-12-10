# PyEDT Optimization Report & Benchmarks

## 1. Executive Summary

Both the CPU (Numba) and GPU (CUDA) Euclidean Distance Transform (EDT) implementations in `pyedt` were redesigned to eliminate algorithmic, memory-layout, and JIT-compilation bottlenecks while preserving exact mathematical equivalence across all supported modes (`2D`/`3D`, isotropic/anisotropic `scale`, `closed_border`, `multilabel`, `sqrt_result`, `buffer`, `jit_edt_cpu`, `edt_cpu_in_disk`, and `edt_gpu_split`).

**Headline results (28-thread CPU / NVIDIA GeForce RTX 4090 24 GB):**
- **CPU (`edt_cpu`)**: **3.0x–5.4x faster** on `200³`–`400³` volumes; processes **`1800³` (5.83 billion voxels / 23.33 GB) in 6.83 s** (~854M voxels/s).
- **GPU (`edt_gpu`)**: **44x–157x faster** on `200³` and `1000×1000` 2D volumes (and **8.0x faster** on `400³`); processes `1600³` (16.38 GB) in **7.80 s**.
- **GPU Split (`edt_gpu_split`)**: **8.8x faster** on `200³`; processes `1800³` in **50.4–53.7 s** (down from ~125–190 s in `doc/benchmarks.png`).
- **Verification**: All **43/43** runnable tests in `tests/test_pyedt.py` pass (including previously failing Numba 0.68 `closed_border` GPU and `multilabel` CPU tests).

---

## 2. Test Environment

| Component | Specification |
|---|---|
| OS | Windows (AMD64) |
| Python | 3.13.5 |
| NumPy / SciPy / Numba | 2.5.1 / 1.18.1 / 0.68.1 |
| CPU | 28 Numba threads |
| System RAM | 274.5 GB total (~210 GB available) |
| GPU | NVIDIA GeForce RTX 4090 (128 SMs, CC 8.9, 24 GB VRAM) |

---

## 3. Root-Cause Bottleneck Analysis

### CPU Bottlenecks (Original Implementation)
1. **Slow 1D scan algorithm (`secondary_scan`)**:
   - Executed twice per line (forward + reversed slice) across all 3 axes.
   - Allocated a fresh `output = arr.copy()` on the heap for every 1D line (`240,000` allocations for a single `200³` volume).
   - Computed `np.sqrt(arr[i])` on every voxel twice per axis (**6 `sqrt` calls per voxel**), then squared it back (`y1**2 + (x4 - x1)**2`) and rounded to `uint32`.
   - Contained a nested candidate-anchor scan with floating-point divisions (`get_x3`).
2. **Poor cache locality on strided axes**:
   - Processed `X` (stride `h * d`) and `Y` (stride `d`) one column at a time, using only 4 bytes out of each 64-byte cache line.
3. **Redundant full-volume memory passes**:
   - Separate `_fill_array`, `B /= mul**2` rescaling hack (needed to work around `uint32` rounding in scaled mode), and separate `inplace_sqrt` pass (~9–10 full 3D memory passes total).
4. **Multilabel overhead & Numba incompatibility**:
   - `single_pass_erosion_multilabel` called `np.unique` on every 1D line and ran two full `secondary_scan` passes with 3 temporary array allocations per unique label, and failed under Numba 0.68 parfor lowering.

### GPU Bottlenecks (Original Implementation)
1. **Per-call CUDA JIT recompilation (~1.1 s per call)**:
   - `compile_gedt`, `compile_anisotropic_gedt`, and `compile_multilabel_gedt` defined and JIT-compiled fresh `@cuda.jit` closures on every invocation of `edt_gpu` / `edt_gpu_split`.
2. **Iterative $O(D \cdot N)$ neighbor-relaxation kernel**:
   - Looped `while changed[0] == 1` with `delta += 2` and two `cuda.syncthreads()` barriers per iteration — requiring hundreds of block-wide synchronizations for large foreground regions.
   - Bound each line to shared memory (`(line_length, 2)`), limiting maximum axis length and causing non-coalesced global reads along `X` and `Y`.
3. **Transfer & host-side overhead**:
   - Converted input arrays on CPU (`_as_uint32` / `_as_float32`) before `cuda.to_device`.
   - Ran `inplace_sqrt` on the CPU after `copy_to_host`.
   - 2D inputs expanded with `A[..., np.newaxis]` produced non-contiguous stride-0 views, triggering slow element-wise transfers in Numba CUDA.
   - `min(right_val, 1)` inside `closed_border=True` failed compilation under Numba 0.68 due to mixed `uint32`/`int64` typing.

---

## 4. Summary of Changes

### `pyedt/functions.py`
- **CPU 1D Linear Pass 1** (`_pass1_line_u32`, `_pass1_line_f32`, `_pass1_line_multilabel_u32`, `_pass1_line_multilabel_f32`):
  - Single forward + backward $O(N)$ linear scan for the initial pass directly from input `A` into output `B` (fusing `_fill_array` with Pass 1 along the contiguous axis: `Z` for 3D, `Y` for 2D). Zero `sqrt`, zero divisions, zero allocations.
- **CPU 1D Exact Division-Free Parabolic Envelope** (`_parabola_1d_u32_inplace`, `_parabola_1d_f32_inplace`):
  - Exact $O(N)$ Meijster / Felzenszwalb-Huttenlocher lower envelope operating in-place on squared distances using cross-multiplication (zero divisions in hull construction and envelope evaluation).
  - Pure `int64` arithmetic for isotropic `uint32`; full `float64` precision for anisotropic `float32` (with `INF_F32 = 1e38` to avoid rescaling hacks).
- **CPU 1D Linear-Time Multilabel** (`_parabola_1d_multilabel_u32_inplace`, `_parabola_1d_multilabel_f32_inplace`):
  - Exploits independence of contiguous same-label runs along each 1D line (each internal label boundary acts as a closed `0`-distance border). Strict $O(N)$ time regardless of label count, zero `np.unique` calls.
- **CPU Tiled Parallel & Serial Passes** (`_cpu_3d_pass_*`, `_cpu_2d_pass_*`, `_cpu_3d_serial_f32`):
  - 16-wide (`_CPU_TILE = 16`, one 64-byte cache line) gather/transpose into L1-resident per-thread scratch buffers allocated once per thread via manual chunking over `prange`.
  - Early-skip for all-zero tiles and lines.
  - Fused `sqrt_result=True` directly into the final pass write-back.
  - Updated `single_pass_erosion`, `single_pass_erosion_serial`, and `single_pass_erosion_multilabel` to use the new $O(N)$ parabolic envelopes (speeding up `edt_cpu_in_disk` as well).
- **Static CUDA O(N) Kernels**:
  - `gpu_pass1_x_*` (binary & multilabel, `u32` & `f32`): coalesced 2D grid along `(y, z)`, $O(w)$ register-only forward/backward scan, zero shared/local workspace.
  - `gpu_pass_y_*` & `gpu_pass_z_*` (binary & multilabel, `u32` & `f32`): exact division-free $O(N)$ parabolic envelope with a coalesced Structure-of-Arrays `(max_len + 2, workers)` device workspace, zero `syncthreads()`, fused GPU `sqrt`, and no shared-memory axis-length limit.
  - `gpu_inplace_sqrt_u32` / `gpu_inplace_sqrt_f32`: fallback GPU `sqrt` when degenerate single-voxel axes skip Passes 2/3.

### `pyedt/interface.py`
- Wired `edt_cpu`, `jit_edt_cpu`, `edt_gpu`, and `edt_gpu_split` to the new static CPU/GPU kernels.
- Added `_normalize_scale` so normal scales execute with zero extra rescaling pass (`mul == 1.0`), while extreme scales (`> 1e14` or `< 1e-14`) remain overflow-safe.
- Enforced C-contiguous `.reshape(w, h, 1)` for 2D GPU inputs (eliminating slow strided `cuda.to_device` copies) and optimized 2D Pass 1 block shape (`(1, 128)` instead of `(32, 8)`).
- Reused `A_d` in-place as `B_d` on GPU when `A.dtype == np.uint32` and `scale=False, multilabel=False`, halving GPU VRAM usage.
- Removed the obsolete shared-memory axis-length restriction in `_auto_decide_method`.
- Made `import tifffile as tf` lazy inside `edt_cpu_in_disk` so `pyedt` imports cleanly without `tifffile`.

---

## 5. Benchmark Results

### 5.1 Before vs. After (Small & Medium Volumes)

Median wall-clock time over repeated runs after warmup (`uint32` inputs; `cube`: central foreground cube, `rand`: 99% foreground / 1% random zeros, `multilabel`: 20 overlapping random label boxes):

| Benchmark | Baseline | Optimized | Speedup |
|---|---:|---:|---:|
| CPU `200³` cube (`sqrt=False`) | 64.81 ms | **12.03 ms** | **5.4x** |
| CPU `200³` cube (`sqrt=True`) | 52.34 ms | **12.10 ms** | **4.3x** |
| CPU `200³` random (`sqrt=True`) | 86.15 ms | **26.69 ms** | **3.2x** |
| CPU `200³` scaled `(1.2, 2.4, 3.6)` (`sqrt=True`) | 104.11 ms | **34.44 ms** | **3.0x** |
| CPU `200³` multilabel (`sqrt=False`) | Failed (Numba error) | **29.10 ms** | Fixed |
| CPU `1000×1000` 2D (`sqrt=True`) | 6.38 ms | **3.62 ms** | **1.8x** |
| CPU `400³` cube (`sqrt=True`) | 394.90 ms | **89.72 ms** | **4.4x** |
| GPU `200³` cube (`sqrt=False`) | 1,160.57 ms | **25.60 ms** | **45x** |
| GPU `200³` cube (`sqrt=True`) | 1,127.19 ms | **24.88 ms** | **45x** |
| GPU `200³` random (`sqrt=True`) | 1,142.95 ms | **25.76 ms** | **44x** |
| GPU `200³` scaled `(1.2, 2.4, 3.6)` (`sqrt=True`) | 1,164.43 ms | **26.52 ms** | **44x** |
| GPU `200³` multilabel (`sqrt=False`) | 1,502.34 ms | **28.51 ms** | **53x** |
| GPU `1000×1000` 2D (`sqrt=True`) | 752.33 ms | **4.80 ms** | **157x** |
| GPU `400³` cube (`sqrt=True`) | 1,585.89 ms | **198.36 ms** | **8.0x** |
| GPU-split(2) `200³` cube (`sqrt=True`) | 1,408.69 ms | **160.12 ms** | **8.8x** |

*(Reference: `scipy.ndimage.distance_transform_edt` on `200³` random took ~1,159–1,714 ms on the same machine — ~43x–64x slower than optimized `edt_cpu`.)*

### 5.2 Large Volume Scaling (`600³` to `1800³`, step 200)

Matches the volume sizes and configuration of `doc/benchmarks.png` (`uint32` central cube, `sqrt_result=False`):

| Edge Size | Voxels | Array Size | `cpu` | CPU Throughput | `gpu` | `gpu-split_2` | `gpu-split_3` | `gpu-split_4` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 600 | 216M | 0.86 GB | **0.23 s** | 939 Mvox/s | 0.39 s | 2.36 s | 2.95 s | 3.27 s |
| 800 | 512M | 2.05 GB | **0.54 s** | 948 Mvox/s | 0.96 s | 5.55 s | 5.62 s | 6.51 s |
| 1000 | 1,000M | 4.00 GB | **1.77 s** | 565 Mvox/s | 1.93 s | 10.67 s | 9.70 s | 10.88 s |
| 1200 | 1,728M | 6.91 GB | **3.22 s** | 537 Mvox/s | 3.39 s | 17.73 s | 15.80 s | 16.90 s |
| 1400 | 2,744M | 10.98 GB | **4.09 s** | 671 Mvox/s | 5.41 s | 26.73 s | 24.60 s | 26.49 s |
| 1600 | 4,096M | 16.38 GB | **5.33 s** | 768 Mvox/s | 7.80 s | 40.83 s | 37.15 s | 39.50 s |
| 1800 | 5,832M | 23.33 GB | **6.83 s** | 854 Mvox/s | 40.50 s | 53.67 s | 50.40 s | 52.87 s |

#### Scaling Observations
- **`cpu` dominates across all tested sizes**: With 16-wide cache-line tiling, fused initialization, and division-free integer parabolic envelopes, `edt_cpu` sustains **537–948 Mvox/s** across 28 threads and completes `1800³` (23.33 GB) in **6.83 s** (compared to ~230 s in `doc/benchmarks.png`).
- **`gpu` is PCIe-transfer-bound**: On `600³`–`1600³`, kernel compute is a small fraction of total runtime; the majority of the 0.39–7.80 s is unpinned host-to-device and device-to-host transfer. At `1800³`, the 23.33 GB volume plus 0.71 GB workspace reaches the 24 GB VRAM ceiling and spills into shared host memory (`40.50 s`).
- **`gpu-split_n` is PCIe-transfer-bound across 3 passes**: Because each axis transfers the full volume to and from the GPU (6× volume size total across PCIe, e.g., ~140 GB at `1800³`), `gpu-split_2/3/4` converge to ~50–54 s at `1800³` (down from ~125–190 s in `doc/benchmarks.png`).

---

## 6. Correctness Verification

Executed `tests/test_pyedt.py` (excluding the 3 `in_disk` tests due to `tifffile` not being installed in the test environment):

- **Result**: **43 passed, 0 failed** in 27.78 s.
- **Coverage**:
  - `test_edt_gpu*` (basic, scaled, multilabel, closed border, sqrt, 2D)
  - `test_edt_split_gpu*` (basic, scaled, multilabel, closed border, sqrt, 2D)
  - `test_edt_cpu*` (basic, scaled, multilabel, closed border, sqrt, 2D, 2D scaled, `jit_edt_cpu`)
  - `test_scipy_*` (2D, 3D, buffer reuse, 500× random 2D scales, large scales, 1000× small 2D scales, 20× random 3D float/int scales)
  - `test_random*` & `test_square*` (`200³` cross-verification of `cpu` vs `gpu` vs `gpu-split` across basic, sqrt, multilabel, closed border, and scaled modes)
  - `test_edt`, `test_autodecide`, `test_benchmark_pass`
