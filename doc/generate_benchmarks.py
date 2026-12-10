"""Reproducible benchmark runner and plot generator for doc/benchmarks.png.

Usage:
    # Run full benchmarks (600^3..1800^3) and generate doc/benchmarks.png:
    python doc/generate_benchmarks.py

    # Re-generate doc/benchmarks.png from recorded/saved results without re-running:
    python doc/generate_benchmarks.py --plot-only

    # Custom sizes / repeated runs:
    python doc/generate_benchmarks.py --sizes 600 800 1000 --runs 3
"""

import argparse
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SIZES = (600, 800, 1000, 1200, 1400, 1600, 1800)
DEFAULT_SEGMENTS = (2, 3, 4)

OLD_HW_NOTE = "Old: Windows 10, AMD Ryzen 7 2700, 64 GB RAM, GeForce RTX 3090 Ti"
DEFAULT_NEW_HW_NOTE = "New: Windows, 28-thread Intel CPU, 256 GB RAM, GeForce RTX 4090 (24 GB)"

# Previous timings digitized from the original doc/benchmarks.png (uint32 central cube, sqrt_result=False)
OLD_PYEDT_TIMES = {
    "cpu":         [4.71, 11.66, 16.70, 30.80, 53.00, 160.72, 213.95],
    "gpu":         [3.01,  4.27,  7.15, 11.18, 38.71,  32.75, 231.01],
    "gpu-split_2": [4.98,  8.82, 15.85, 27.31, 49.08,  66.50, 137.85],
    "gpu-split_3": [5.40,  9.33, 16.53, 28.48, 41.51,  66.70, 184.78],
    "gpu-split_4": [5.41, 10.14, 17.97, 30.97, 44.51,  66.72, 125.02],
}

OLD_OTHER_LIBS = {
    "ndimage": ([600, 800, 1000, 1200], [47.73, 141.75, 261.93, 548.77]),
    "sitk":    (list(DEFAULT_SIZES), [6.77, 13.78, 26.19, 72.54, 75.65, 134.05, 366.13]),
    "edt":     (list(DEFAULT_SIZES), [4.33, 12.86, 28.88, 48.40, 67.66, 212.46, 336.72]),
}

# Recorded optimized timings from doc/optimization_report.md (section 5.2)
DEFAULT_NEW_TIMES = {
    "cpu":         [0.23, 0.54,  1.77,  3.22,  4.09,  5.33,  6.83],
    "gpu":         [0.39, 0.96,  1.93,  3.39,  5.41,  7.80, 40.50],
    "gpu-split_2": [2.36, 5.55, 10.67, 17.73, 26.73, 40.83, 53.67],
    "gpu-split_3": [2.95, 5.62,  9.70, 15.80, 24.60, 37.15, 50.40],
    "gpu-split_4": [3.27, 6.51, 10.88, 16.90, 26.49, 39.50, 52.87],
}

COLORS = {
    "cpu":         "#1f77b4",
    "gpu":         "#ff7f0e",
    "gpu-split_2": "#2ca02c",
    "gpu-split_3": "#d62728",
    "gpu-split_4": "#9467bd",
    "ndimage":     "#8c564b",
    "sitk":        "#e377c2",
    "edt":         "#7f7f7f",
}


def detect_hardware_note():
    from numba import cuda, get_num_threads

    os_name = platform.system()
    threads = get_num_threads()
    gpu_str = "no CUDA GPU"
    if cuda.is_available():
        dev = cuda.get_current_device()
        name = dev.name.decode() if isinstance(dev.name, bytes) else str(dev.name)
        _, total_mem = cuda.current_context().get_memory_info()
        gpu_str = f"{name} ({total_mem / (1024**3):.0f} GB)"
    return f"New: {os_name}, {threads}-thread CPU, {gpu_str}"


def make_central_cube(size):
    arr = np.zeros((size, size, size), dtype=np.uint32)
    q1, q3 = size // 4, 3 * size // 4
    arr[q1:q3, q1:q3, q1:q3] = 1
    return arr


def warmup(sqrt_result=False):
    import pyedt
    from numba import cuda

    w = make_central_cube(32)
    _ = pyedt.edt(w, force_method="cpu", sqrt_result=sqrt_result)
    if cuda.is_available():
        _ = pyedt.edt(w, force_method="gpu", sqrt_result=sqrt_result)
        _ = pyedt.edt(w, force_method="gpu-split", minimum_segments=2, sqrt_result=sqrt_result)
    del w
    gc.collect()


def time_call(fn, runs=1):
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        res = fn()
        t1 = time.perf_counter()
        samples.append(t1 - t0)
        del res
        gc.collect()
    return float(np.median(samples))


def run_benchmarks(sizes=DEFAULT_SIZES, segments=DEFAULT_SEGMENTS, runs=1, sqrt_result=False):
    import pyedt
    from numba import cuda

    has_cuda = cuda.is_available()
    print("Warming up Numba CPU/CUDA kernels...")
    warmup(sqrt_result=sqrt_result)

    keys = ["cpu"] + (["gpu"] + [f"gpu-split_{s}" for s in segments] if has_cuda else [])
    results = {k: [] for k in keys}

    for size in sizes:
        gb = (size ** 3) * 4 / 1e9
        print(f"\n--- Size {size}^3 ({gb:.2f} GB) ---")
        arr = make_central_cube(size)

        t_cpu = time_call(lambda: pyedt.edt(arr, force_method="cpu", sqrt_result=sqrt_result), runs=runs)
        results["cpu"].append(round(t_cpu, 4))
        print(f"  cpu        : {t_cpu:.3f} s")

        if has_cuda:
            try:
                t_gpu = time_call(lambda: pyedt.edt(arr, force_method="gpu", sqrt_result=sqrt_result), runs=runs)
                results["gpu"].append(round(t_gpu, 4))
                print(f"  gpu        : {t_gpu:.3f} s")
            except Exception as exc:
                results["gpu"].append(None)
                print(f"  gpu        : FAILED ({exc})")

            for seg in segments:
                key = f"gpu-split_{seg}"
                try:
                    t_sp = time_call(
                        lambda s=seg: pyedt.edt(
                            arr, force_method="gpu-split", minimum_segments=s, sqrt_result=sqrt_result
                        ),
                        runs=runs,
                    )
                    results[key].append(round(t_sp, 4))
                    print(f"  {key:11s}: {t_sp:.3f} s")
                except Exception as exc:
                    results[key].append(None)
                    print(f"  {key:11s}: FAILED ({exc})")

        del arr
        gc.collect()

    return results


def plot_benchmarks(
    sizes,
    new_times,
    output_path,
    old_times=OLD_PYEDT_TIMES,
    other_libs=OLD_OTHER_LIBS,
    old_hw_note=OLD_HW_NOTE,
    new_hw_note=DEFAULT_NEW_HW_NOTE,
):
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=150)
    ax.set_yscale("log")

    # New optimized pyedt curves (solid lines, filled circles)
    for key in ("cpu", "gpu", "gpu-split_2", "gpu-split_3", "gpu-split_4"):
        if key not in new_times:
            continue
        xs = [s for s, v in zip(sizes, new_times[key]) if v is not None]
        ys = [v for v in new_times[key] if v is not None]
        if not xs:
            continue
        ax.plot(
            xs,
            ys,
            "o-",
            color=COLORS[key],
            linewidth=2.2,
            markersize=6,
            label=f"{key} (new)",
            zorder=4,
        )

    # Old pyedt curves (dashed lines, hollow circles)
    old_sizes = list(DEFAULT_SIZES)
    for key in ("cpu", "gpu", "gpu-split_2", "gpu-split_3", "gpu-split_4"):
        if key not in old_times:
            continue
        ax.plot(
            old_sizes,
            old_times[key],
            "o--",
            color=COLORS[key],
            markerfacecolor="white",
            markeredgewidth=1.4,
            linewidth=1.3,
            markersize=5,
            alpha=0.6,
            label=f"{key} (old)",
            zorder=2,
        )

    # External library baselines (dotted lines, distinct markers)
    markers_other = {"ndimage": "s", "sitk": "^", "edt": "D"}
    for key in ("ndimage", "sitk", "edt"):
        if key not in other_libs:
            continue
        xs, ys = other_libs[key]
        ax.plot(
            xs,
            ys,
            linestyle=":",
            marker=markers_other[key],
            color=COLORS[key],
            linewidth=1.5,
            markersize=5,
            alpha=0.8,
            label=f"{key} (old)",
            zorder=3,
        )

    all_sizes = sorted(set(sizes) | set(old_sizes))
    ax.set_xticks(all_sizes)
    ax.set_xlabel("Volume edge size", fontsize=11)
    ax.set_ylabel("Run time [s]", fontsize=11)
    ax.set_title("PyEDT Benchmarks: Optimized (new) vs. Previous (old)", fontsize=12.5, pad=10)
    ax.grid(True, which="major", linestyle="-", alpha=0.3)
    ax.grid(True, which="minor", linestyle=":", alpha=0.15)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        fontsize=9,
    )

    footer = f"{old_hw_note}   |   {new_hw_note}"
    fig.text(
        0.5,
        0.01,
        footer,
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#444444",
    )

    fig.tight_layout(rect=[0.0, 0.045, 1.0, 1.0])
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    parser = argparse.ArgumentParser(description="Run PyEDT benchmarks and generate doc/benchmarks.png.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip running benchmarks and plot from --results-json (if present) or recorded defaults.",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        help="Volume edge sizes to benchmark (default: 600 800 1000 1200 1400 1600 1800).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of timed runs per size/method (median is plotted, default: 1).",
    )
    parser.add_argument(
        "--sqrt",
        action="store_true",
        help="Benchmark with sqrt_result=True (default: False, matching doc/benchmarks.png).",
    )
    parser.add_argument(
        "--results-json",
        type=Path,
        default=None,
        help="Optional JSON file to save (when benchmarking) or load (with --plot-only) results.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "doc" / "benchmarks.png",
        help="Output PNG path (default: doc/benchmarks.png).",
    )
    args = parser.parse_args()

    if args.plot_only:
        if args.results_json and args.results_json.exists():
            data = json.loads(args.results_json.read_text(encoding="utf-8"))
            sizes = data["sizes"]
            new_times = data["new_times"]
            new_hw_note = data.get("new_hw_note", DEFAULT_NEW_HW_NOTE)
        else:
            sizes = list(DEFAULT_SIZES)
            new_times = DEFAULT_NEW_TIMES
            new_hw_note = DEFAULT_NEW_HW_NOTE
    else:
        sizes = args.sizes
        new_times = run_benchmarks(sizes=sizes, runs=args.runs, sqrt_result=args.sqrt)
        new_hw_note = detect_hardware_note()
        if args.results_json:
            payload = {
                "sizes": sizes,
                "sqrt_result": args.sqrt,
                "runs": args.runs,
                "new_hw_note": new_hw_note,
                "new_times": new_times,
            }
            args.results_json.parent.mkdir(parents=True, exist_ok=True)
            args.results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Saved results to {args.results_json}")

    plot_benchmarks(
        sizes=sizes,
        new_times=new_times,
        output_path=args.output,
        new_hw_note=new_hw_note,
    )


if __name__ == "__main__":
    main()
