# CPU EDT optimizations

This note covers the changes to the CPU path of `pyedt.edt` (`force_method="cpu"`, and `edt()` when it chooses the CPU) and how they were checked. Changes are in `pyedt/functions.py` and `pyedt/interface.py` (wiring the fused Z+Y pass). The public API and the GPU kernels did not change.

On the README's benchmark image (porespy blobs, `doc/generate_benchmarks.py --image blobs`), the CPU path is now 2.6–3.3× faster than the 1.0 release at every size from 600³ to 1800³ (sections 1–4 together; see [section 4](#4-third-pass-optimizations-flat-sweep-loops-vectorized-float32-maximum-prefetch)). Results are bit-identical to the release, except for 1-ULP differences in some anisotropic float32 cases (see [Correctness](#correctness)).

## Background

The EDT is computed in three separable passes:

1. **Pass 1 (z, the last axis):** a forward and a backward linear scan per line that give the 1D distance to the nearest zero.
2. **Passes 2 and 3 (y, then x):** for each line, the lower envelope of parabolas `F[p] + (q - p)²` (Felzenszwalb & Huttenlocher), which turns the 1D result into the 2D and then the 3D one.

Profiling showed that passes 2 and 3 took most of the time, at about 45 cycles per voxel on fragmented images. Most of that went to branch mispredictions. The envelope scan's push/pop decisions depend on the data, so on porous or noisy images the CPU guesses wrong on most samples.

## 1. Unsigned indices in the numba hot loops

Numba checks every signed array index for a negative value, so that `a[-1]` wraps around. In tight loops that check adds a branch on every access and keeps LLVM from vectorizing the loop.

All hot CPU loops now index with `np.uint64`. That covers pass 1, the envelope scans, the block copies and the multilabel passes. This alone made the envelope scan 1.3–1.9× faster and the block copies (gather and scatter) about 3× faster. It also benefits code paths that otherwise did not change: `jit_edt_cpu`, the on-disk path and the multilabel passes.

**Caution for future edits:** in numba, an expression that mixes `uint64` and `int64` is promoted to `float64`. Keep index arithmetic all-unsigned, using `np.uint64(...)` constants such as `one` and `un`. A backward loop is written as `for kr in range(un): k = un - one - kr` so the index never goes negative.

## 2. Offset sweep for passes 2 and 3

The y and x passes now process lines in **blocks of 32 parallel lines** (`_SWEEP_TZ`), copied into an `(n, 32)` buffer `Fb` so that the 32 lines sit side by side in memory. Each block is then solved by `_solve_block_u32` / `_solve_block_f32` with one of two methods per column.

### The sweep

For offsets r = 1, 2, 3, …:

```
D[q] = min(D[q], F[q - r] + r², F[q + r] + r²)
```

The sweep stops as soon as `r² ≥ max(D)`. The result is exact: a sample at distance r can only lower `D[q]` if `r² < D[q]`. The work is the same at every element, so it vectorizes across the 32 columns (AVX2/AVX-512) with no data-dependent branches. When distances are short, as in porous media or noise, it needs only a few offsets and beats the envelope by a wide margin.

The sweep runs in **strips of 32 rows** (`_SWEEP_STRIP`). Each strip stays in L1/L2 cache and stops at its own maximum, so a few long distances elsewhere in the line don't make every strip run long. With the earlier 128-row strips, the y and x passes on the porespy image were 26% slower.

### Choosing a method per column

While building the block, the solver records two things for each column: its maximum and the number of zero/non-zero transitions.

| Column | Method |
|---|---|
| all zero | nothing to do |
| at least n/128 transitions (`_SWEEP_TD`) | sweep |
| fewer transitions (smooth line, few objects) | envelope |

The envelope is fast on smooth lines because its branches are predictable there. The sweep would need many offsets on such lines.

The sweep is capped at offset 64 (`_SWEEP_R`). If a strip still holds values above r² at that point, the columns that hold them are switched to the envelope. At that point offsets 1…r−1 have been applied, so any value ≤ r² is already exact. Those columns are then recomputed from `Fb` by the envelope, so the cap never changes the result; it only limits wasted work.

An earlier version sent every column whose *input* maximum was above 64² to the envelope. On the porespy image, the long straight runs (up to 348 voxels along z) made 70% of the y-pass columns fall back, even though the final distances are at most 6 voxels. Basing the decision on the transition count plus the cap fixed that: the old-vs-new speedup on the README benchmark went from 1.0–1.4× to 1.6–1.8×.

When a block has no swept columns, the solver copies the block transposed into `T`, runs the envelope there with the sqrt fused, and writes it back without going through `D`.

### Block width and load balance

- **Block width:** lines longer than 2048 (`_SWEEP_LONG_LINE`) use 16-column blocks so the buffers fit in L2. The width is halved again (down to 8) when there are too few blocks to keep every thread busy.
- **Load balance:** the work is split into 8 chunks per thread (`_CHUNKS_PER_THREAD`) instead of one, so threads that get the faster regions of the image don't sit idle.

### Memory

Each thread uses three `n × 32` buffers (`Fb`, `D`, `T`) instead of one `16 × n` tile. At 1800³ with 28 threads that comes to about 19 MB in total, compared with about 3 MB before, against a 23 GB image. The image and output allocations did not change.

## Correctness

These checks compare the new code with the previous release:

- **Test suite:** `pytest`, 49 passed (also 49 before the changes).
- **Element-by-element comparison, 672 cases:**
  - Shapes: 2D and 3D, including degenerate ones such as `(1, 64, 64)` and `(64, 1, 64)`.
  - Images: random, blobs, cube, single zero voxel, all foreground.
  - Options: `closed_border`, `sqrt_result`, and isotropic and anisotropic `scale`.
  - Result: 662 bit-identical. The other 10 are anisotropic float32 cases that differ by 1 ULP (relative difference < 1e-7).
- **Multilabel:** 48 cases, all bit-identical.

**Why the 1-ULP cases occur:** the envelope chooses the winning parabola by comparing intersection points in float64 and then rounds that one value to float32. The sweep rounds every candidate to float32 and takes the smallest. When two candidates are within about 1e-7 of each other, which only happens with non-integer scales, rounding can put the "losing" candidate one float32 step below the winner. Both answers are correctly rounded values of essentially the same distance. The uint32 (isotropic) path uses exact integer arithmetic and is always bit-identical.

## Benchmarks

Machine: Intel Core i9-10940X (14 cores, 28 threads, AVX-512), Windows 11, Python 3.13, numba 0.68. All runs use `force_method="cpu"`; old and new ran alternately on the same arrays.

**README benchmark image** (porespy blobs, periodic 500³ tile, uint32, `sqrt_result=False`), best of 3 runs:

| Size | Old | New | Speedup |
|---|---|---|---|
| 600³ | 0.44 s | 0.25 s | 1.76× |
| 800³ | 0.96 s | 0.58 s | 1.67× |
| 1000³ | 1.93 s | 1.11 s | 1.74× |
| 1200³ | 3.59 s | 2.21 s | 1.63× |
| 1400³ | 6.37 s | 3.98 s | 1.60× |
| 1600³ | 9.10 s | 5.40 s | 1.68× |
| 1800³ | 12.75 s | 7.97 s | 1.60× |

**Other images at 512³**, best of 5 runs:

| Image | uint32, sqrt | float32, scale (1, 1, 2) |
|---|---|---|
| blobs (fragmented) | 2.27× | 2.02× |
| solid central cube | 1.39× | 1.45× |
| 1% random zeros | 1.74× | 1.52× |
| 50% random noise | 2.18× | 2.30× |

**2D 8192²:** blobs 1.42×, noise 1.60×, square 1.20×.

**Multilabel 512³:** 0.39 s → 0.35 s.

Part of every `edt()` call is spent mapping in memory for the new output array the first time it is written: about 0.67 s at 1000³ on this machine. To avoid that cost on repeated calls, pass a preallocated `buffer=`.

`doc/benchmarks.png` was not regenerated. It was produced on the README's machine (Ryzen 9 7950X, RTX 3090 Ti), so for a comparable chart, rerun `python doc/generate_benchmarks.py --image blobs` there. If you run it on another machine, note two limits: the `edt` reference library segfaults at 1800³ (above 2³² voxels), and on a 24 GB GPU the plain `gpu` method at 1800³ can spill into system memory and run very slowly.

## 3. Second-pass CPU optimizations (SIMD narrowing, branchless Pass 1, fused Z+Y)

Assembly inspection and per-pass profiling of the initial sweep implementation (`39ffeec`) uncovered six additional bottlenecks that were eliminated in `pyedt/functions.py` and `pyedt/interface.py`:

1. **Eliminating `uint64` promotion in `_sweep_u32`:** in Numba, `Fb[j - r, t] + r2` promotes `uint32 + uint32` to `uint64`, causing LLVM to emit `vpmovzxdq` → `vpaddq` → `vpminuq` → `vpmovqd` on every voxel. Explicitly narrowing with `np.uint32(...)` emits pure 32-bit `vpminud` / `vpaddd` on `ymm` registers.
2. **Combined `j ± r` sweep pass:** for interior rows (`max(j0, r) <= j < min(j1, n - r)`), both offsets are applied together as `min(D[j, t], min(Fb[j - r, t], Fb[j + r, t]) + r2)`, halving `D` loads/stores and halving additions per offset.
3. **Pure `float32` SIMD in `_sweep_f32`:** hoisting `r2 = np.float32(s2 * (r * r))` once per offset eliminates per-voxel `float32 -> float64 -> float32` conversions, emitting pure `vminps` + `vaddps`.
4. **Branchless Pass 1 (`_pass1_line_u32`, `_pass1_line_f32`):** replaced nested `if/elif` branches with branchless `cmov` forward/backward linear scans (squaring once at the end), cutting `noise50%` Pass Z from 63.1 ms to 25.3 ms (~2.5× faster).
5. **Vectorized `vsqrtps` in `_solve_block_u32` / `_solve_block_f32`:** because output distances are always ≤ input distances and IEEE-754 `float32` represents every integer `< 2²⁴` (`16,777,216`) exactly (verified 0 bit differences across all 16,777,216 values), blocks with `bmax < 16777216` use vectorized `vcvtudq2ps` + `vsqrtps` instead of scalar `float64` `sqrt` + `INF_U32` branch.
6. **Fused Pass Z + Pass Y per slice (`_cpu_3d_pass_zy_u32`, `_cpu_3d_pass_zy_f32`):** for 3D non-multilabel volumes with `w >= nt`, Pass Z and Pass Y run back-to-back per `i`-slice so `B[i]` stays hot in L2/L3 cache between passes, avoiding a full-volume DRAM round-trip and thread barrier.

### Head-to-head vs. `39ffeec`

Alternating runs on the exact same arrays on the i9-10940X (28 Numba threads); all 11 cases are **bit-exact** against `39ffeec`, and all **49/49** tests in `tests/test_pyedt.py` pass:

**`512³` (best of 5, preallocated `buffer=`):**

| Benchmark | `39ffeec` | Current | Speedup |
|---|---:|---:|---:|
| `blobs 512³ u32 sqrt=True` | 112.6 ms | **90.6 ms** | **1.24×** |
| `blobs 512³ u32 sqrt=False` | 114.4 ms | **89.1 ms** | **1.28×** |
| `blobs 512³ f32 (1,1,2) sqrt` | 181.8 ms | **148.4 ms** | **1.22×** |
| `cube 512³ u32 sqrt=True` | 123.7 ms | **106.7 ms** | **1.16×** |
| `cube 512³ f32 (1,1,2) sqrt` | 137.4 ms | **130.1 ms** | **1.06×** |
| `rand1% 512³ u32 sqrt=True` | 158.5 ms | **128.8 ms** | **1.23×** |
| `noise50% 512³ u32 sqrt=True` | 129.6 ms | **83.6 ms** | **1.55×** |

**Large volumes (best of 3, no buffer — includes OS first-touch page-fault time):**

| Benchmark | `39ffeec` | Current | Speedup | Throughput |
|---|---:|---:|---:|---:|
| `blobs 1000³ u32 sqrt=False` | 844.0 ms | **664.6 ms** | **1.27×** | 1.50 Gvox/s |
| `blobs 1000³ u32 sqrt=True` | 869.2 ms | **702.2 ms** | **1.24×** | 1.42 Gvox/s |
| `blobs 1600³ u32 sqrt=False` | 4,152.7 ms | **3,773.1 ms** | **1.10×** | 1.09 Gvox/s |
| `blobs 1600³ u32 sqrt=True` | 4,404.0 ms | **3,856.1 ms** | **1.14×** | 1.06 Gvox/s |

## 4. Third-pass optimizations (flat sweep loops, vectorized float32 maximum, prefetch)

Changes are in `pyedt/functions.py` only. They were found by timing each pass against simple copy kernels with the same memory pattern, by timing the block solver alone on real blocks, and by reading the generated assembly.

1. **One flat loop per offset in the sweep.** The offset loops were `for j in rows: for t in range(tk)`, with 32 values per row. LLVM vectorizes the inner loop, but because its length is only known at run time, every row paid for loop setup, an aliasing check between `D` and `Fb` and, where the strip maximum was taken, a horizontal reduction: about 60 cycles per 32-value row per offset. `Fb` and `D` are C-contiguous `(n, tz)` blocks, so a strip of rows is one contiguous range and an offset of r rows is r·tz values. Each offset is now a single loop over the whole strip that also takes the strip maximum, so the stop test is exact at every offset (it was refreshed every 4 offsets). Columns that are not swept (all-zero, envelope, and padding columns past `tk`, whose `Fb` the solver sets to 0) start at 0 in `D`, so the maximum needs no per-column mask. On real blocks this made the solver 1.3–1.7× faster on fragmented images.
2. **Vectorized float32 strip maximum.** LLVM does not vectorize a float max reduction without fast-math flags, because of NaN ordering, so the float32 sweep computed its strip maximum one value at a time. `D` only holds values ≥ 0 or +inf, and for those the float32 bit patterns, with the sign bit cleared, sort like the values. The maximum is now taken over the bits as `uint32`, which vectorizes (`vpmaxud`). Note that in numba `uint32 & uint32` is typed `uint64`; the masked value is wrapped in `np.uint32(...)`, otherwise the reduction becomes a 64-bit `vpmaxuq` loop.
3. **Software prefetch in the block copies.** The y and x passes copy in up to 32 values from each of n rows that are a whole image row or plane apart, which the hardware prefetcher does not follow. A numba intrinsic, `_prefetch` / `_prefetch2`, emits `llvm.prefetch` for the row `_PREFETCH_ROWS` ahead. It is declared through llvmlite's `declare_intrinsic`, which mangles the name for the installed LLVM version, and addresses go through the array's strides, so a non-contiguous `buffer=` works. It is worth 3–5% on fragmented images and is neutral on smooth ones.

### Tried and not kept

Each was measured against the code above:

| Idea | Result |
|---|---|
| 64-column blocks | 5% slower overall (longer sweeps, more L2 pressure) |
| one thread per physical core (14 instead of 28) | slower on every image |
| interleaving blocks across threads for DRAM locality | the copy pattern got 30–60% slower (each thread loses its TLB reuse) |
| computing the z distances straight into each y block from `A` | no faster: the strided write of `B` costs what the saved traffic did |
| streaming z+y through a ring buffer of z rows | slower on porespy even without the envelope fallback |
| skipping finished rows in the sweep | no gain: it puts a reduction back on every row |
| applying offsets in pairs | +11–14% on porespy, −6 to −27% on short-distance images |

After these changes the fused z+y pass runs at about the speed of its memory traffic, and the x pass at about the speed of its block-copy pattern (both measured with copy kernels on this machine).

### Correctness

- **Test suite:** `pytest`, 49 passed.
- **Against `c53e26f`:** bit-identical in all 1,632 cases of the element-by-element comparison. That is the 672-case grid above plus shapes `(29, 31, 33)`, `(40, 64, 96)`, lines of 2,100 along each axis (16-column blocks), and pass-1 lines of 46,400, with an all-background image added. Also bit-identical, including which columns move to the envelope, for 1,000 random sweep inputs (uint32 and float32, open and closed border, values up to `INF`) fed to both versions' `_sweep_u32` / `_sweep_f32`.
- **Against the 1.0 release:** the same 1,632 cases; 16 differ, all anisotropic float32 and by at most 1.07e-7 relative (1 ULP).
- **Multilabel:** 48 cases, bit-identical.
- A strided `buffer=` and a Fortran-ordered input give bit-identical results.

### Benchmarks against `c53e26f`

Same machine as above, 28 threads; `c53e26f` and the new code ran alternately on the same arrays, with a preallocated `buffer=` unless noted.

**1000³, uint32** (best of 5):

| Image | `sqrt_result=False` | `sqrt_result=True` |
|---|---:|---:|
| porespy blobs | 708 → 571 ms (1.24×) | 762 → 566 ms (1.35×) |
| blobs (fragmented) | 534 → 492 ms (1.08×) | 561 → 508 ms (1.10×) |
| 50% random noise | 588 → 539 ms (1.09×) | 548 → 513 ms (1.07×) |
| 1% random zeros | 661 → 600 ms (1.10×) | 741 → 636 ms (1.17×) |
| solid central cube | 653 → 641 ms (1.02×) | 708 → 643 ms (1.10×) |

**Anisotropic float32**, `scale=(1, 1, 2)`, `sqrt_result=True`:

| Image | 512³ (best of 5) | 1000³ (best of 3) |
|---|---:|---:|
| porespy blobs | 258 → 149 ms (1.73×) | 1528 → 735 ms (2.08×) |
| blobs (fragmented) | 144 → 116 ms (1.24×) | 992 → 628 ms (1.58×) |
| 50% random noise | 135 → 112 ms (1.20×) | 772 → 576 ms (1.34×) |
| 1% random zeros | 242 → 157 ms (1.55×) | 1353 → 754 ms (1.79×) |
| solid central cube | 132 → 125 ms (1.05×) | 772 → 725 ms (1.07×) |

**1800³, uint32** (best of 3): porespy blobs 5.08 → 4.60 s (1.11×), with sqrt 5.10 → 4.15 s (1.23×); fragmented blobs 3.77 → 3.33 s (1.13×), with sqrt 3.89 → 3.32 s (1.17×).

**512³, uint32** (best of 7): 0.98–1.16×; the two cases below 1.0 (porespy with sqrt, noise without) are within this machine's run-to-run noise.

**2D 8192²** (best of 7): 1.09–1.30× on blobs and noise; the solid square is unchanged in uint32 (1.00×) and 1.06–1.08× otherwise.

### Cumulative, against the 1.0 release

README benchmark image (porespy blobs, periodic 500³ tile, uint32, `sqrt_result=False`), without `buffer=`, so the output allocation is included; best of 3, alternating:

| Size | 1.0 release | Now | Speedup |
|---|---:|---:|---:|
| 600³ | 0.48 s | 0.15 s | 3.21× |
| 800³ | 1.28 s | 0.39 s | 3.32× |
| 1000³ | 2.16 s | 0.70 s | 3.07× |
| 1200³ | 3.48 s | 1.25 s | 2.79× |
| 1400³ | 5.47 s | 1.96 s | 2.80× |
| 1600³ | 9.58 s | 3.17 s | 3.02× |
| 1800³ | 10.85 s | 4.12 s | 2.63× |

## Constants

All of these are in `pyedt/functions.py`.

| Constant | Value | Meaning |
|---|---|---|
| `_SWEEP_TZ` | 32 | columns per block |
| `_SWEEP_R` | 64 | largest sweep offset before a column switches to the envelope |
| `_SWEEP_TD` | 128 | sweep only columns with at least n / 128 transitions |
| `_SWEEP_STRIP` | 32 | rows per sweep strip |
| `_SWEEP_LONG_LINE` | 2048 | lines longer than this use half-width blocks |
| `_CHUNKS_PER_THREAD` | 8 | work chunks per thread |
| `_PREFETCH_ROWS` | 8 | rows ahead to prefetch when copying a block in |
