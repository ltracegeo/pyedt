"""Reproducible benchmark runner and plot generator for doc/benchmarks.png.

Times the current pyedt (cpu, gpu, gpu-split) and reference libraries
(scipy.ndimage, SimpleITK, edt) on the same image, on this machine.
Reference libraries that are not installed are skipped.

Usage:
    # Run full benchmarks (600^3..1800^3) on the central-cube image:
    python doc/generate_benchmarks.py

    # Run on a porespy blobs image (needs porespy, or a saved tile):
    python doc/generate_benchmarks.py --image blobs
    python doc/generate_benchmarks.py --image blobs --blobs-tile tile.npy

    # Save results, then re-generate the plot later without re-running:
    python doc/generate_benchmarks.py --results-json doc/benchmarks.json
    python doc/generate_benchmarks.py --plot-only --results-json doc/benchmarks.json

    # Custom sizes / repeated runs:
    python doc/generate_benchmarks.py --sizes 600 800 1000 --runs 3

The blobs image is built from one periodic porespy blobs tile (default
500^3, seed 0, porosity 0.5), tiled and cropped to each size. Generating
blobs natively at 1500^3+ needs several float64 volumes (~43 GB each at
1750^3), and tiling a periodic tile keeps the pore size the same at every
size. Every method at a given size runs on the same array.
"""

import argparse
import gc
import itertools
import json
import math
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
REFERENCES = ("ndimage", "sitk", "edt")
# scipy.ndimage is single-threaded and needs ~40 bytes/voxel; above this it takes many minutes.
DEFAULT_NDIMAGE_MAX_SIZE = 1000

BLOBS_TILE_SIZE = 500
BLOBS_SEED = 0
BLOBS_POROSITY = 0.5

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
REFERENCE_MARKERS = {"ndimage": "s", "sitk": "^", "edt": "D"}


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
    return f"{os_name}, {threads}-thread CPU, {gpu_str}"


def make_central_cube(size):
    arr = np.zeros((size, size, size), dtype=np.uint32)
    q1, q3 = size // 4, 3 * size // 4
    arr[q1:q3, q1:q3, q1:q3] = 1
    return arr


def load_blobs_tile(path=None, tile_size=BLOBS_TILE_SIZE):
    """Load a saved blobs tile (.npy), or generate a periodic one with porespy."""
    if path is not None:
        tile = np.load(path)
    else:
        try:
            import porespy as ps
        except ImportError as exc:
            raise SystemExit("--image blobs needs porespy installed, or a saved tile passed with --blobs-tile") from exc
        print(f"Generating {tile_size}^3 porespy blobs tile (seed {BLOBS_SEED})...")
        tile = ps.generators.blobs(
            shape=[tile_size] * 3, porosity=BLOBS_POROSITY, blobiness=1, seed=BLOBS_SEED, periodic=True
        )
    tile = np.ascontiguousarray(tile, dtype=np.uint8)
    if tile.ndim != 3:
        raise ValueError(f"blobs tile must be 3D, got shape {tile.shape}")
    return tile


def make_blobs(size, tile):
    """Tile (and crop) a periodic blobs tile to a size^3 uint32 volume."""
    arr = np.empty((size, size, size), dtype=np.uint32)
    reps = [math.ceil(size / t) for t in tile.shape]
    for idx in itertools.product(*(range(r) for r in reps)):
        dst = tuple(slice(c * t, min((c + 1) * t, size)) for c, t in zip(idx, tile.shape))
        arr[dst] = tile[tuple(slice(0, s.stop - s.start) for s in dst)]
    return arr


def load_references(names):
    """Return {name: module} for the reference libraries that import."""
    loaded = {}
    for name in names:
        try:
            if name == "ndimage":
                from scipy import ndimage as mod
            elif name == "sitk":
                import SimpleITK as mod
            elif name == "edt":
                import edt as mod
            else:
                raise ValueError(f"unknown reference library {name}")
        except ImportError:
            print(f"Skipping {name}: not installed")
            continue
        loaded[name] = mod
    return loaded


def reference_call(name, mod, arr, threads):
    if name == "ndimage":
        return lambda: mod.distance_transform_edt(arr)
    if name == "sitk":
        return lambda: mod.SignedMaurerDistanceMap(mod.GetImageFromArray(arr))
    if name == "edt":
        return lambda: mod.edt(arr, parallel=threads)
    raise ValueError(name)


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


def run_benchmarks(
    sizes=DEFAULT_SIZES,
    segments=DEFAULT_SEGMENTS,
    runs=1,
    sqrt_result=False,
    image="cube",
    blobs_tile=None,
    references=REFERENCES,
    ndimage_max_size=DEFAULT_NDIMAGE_MAX_SIZE,
    ref_threads=1,
    on_size_done=None,
):
    import pyedt
    from numba import cuda

    has_cuda = cuda.is_available()
    print("Warming up Numba CPU/CUDA kernels...")
    warmup(sqrt_result=sqrt_result)
    refs = load_references(references)

    keys = ["cpu"] + (["gpu"] + [f"gpu-split_{s}" for s in segments] if has_cuda else []) + list(refs)
    results = {k: [] for k in keys}

    def record(key, fn):
        try:
            t = time_call(fn, runs=runs)
        except Exception as exc:
            results[key].append(None)
            print(f"  {key:11s}: FAILED ({type(exc).__name__}: {exc})")
        else:
            results[key].append(round(t, 4))
            print(f"  {key:11s}: {t:.3f} s")

    for size in sizes:
        gb = (size ** 3) * 4 / 1e9
        print(f"\n--- {image} {size}^3 ({gb:.2f} GB) ---")
        arr = make_central_cube(size) if image == "cube" else make_blobs(size, blobs_tile)

        record("cpu", lambda: pyedt.edt(arr, force_method="cpu", sqrt_result=sqrt_result))
        if has_cuda:
            record("gpu", lambda: pyedt.edt(arr, force_method="gpu", sqrt_result=sqrt_result))
            for seg in segments:
                record(
                    f"gpu-split_{seg}",
                    lambda s=seg: pyedt.edt(arr, force_method="gpu-split", minimum_segments=s, sqrt_result=sqrt_result),
                )

        for name, mod in refs.items():
            if name == "ndimage" and ndimage_max_size and size > ndimage_max_size:
                results[name].append(None)
                print(f"  {name:11s}: skipped (size > --ndimage-max-size {ndimage_max_size})")
                continue
            record(name, reference_call(name, mod, arr, ref_threads))

        del arr
        gc.collect()
        if on_size_done:
            on_size_done(sizes[: len(results["cpu"])], results)

    return results


def series_label(key, ref_threads):
    if key == "ndimage":
        return "scipy.ndimage"
    if key == "sitk":
        return "SimpleITK (Maurer)"
    if key == "edt":
        return f"edt ({ref_threads} thread{'s' if ref_threads != 1 else ''})"
    if key.startswith("gpu-split_"):
        return f"pyedt gpu-split ({key.split('_')[1]} segments)"
    return f"pyedt {key}"


def plot_benchmarks(sizes, times, output_path, hw_note, image_note, ref_threads=1):
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=150)
    ax.set_yscale("log")

    for key, values in times.items():
        xs = [s for s, v in zip(sizes, values) if v is not None]
        ys = [v for v in values if v is not None]
        if not xs:
            continue
        if key in REFERENCES:
            # Reference libraries: dashed lines, hollow markers
            ax.plot(
                xs,
                ys,
                linestyle="--",
                marker=REFERENCE_MARKERS[key],
                color=COLORS[key],
                markerfacecolor="white",
                markeredgewidth=1.4,
                linewidth=1.6,
                markersize=6,
                label=series_label(key, ref_threads),
                zorder=3,
            )
        else:
            # pyedt: solid lines, filled circles
            ax.plot(
                xs,
                ys,
                "o-",
                color=COLORS.get(key),
                linewidth=2.2,
                markersize=6,
                label=series_label(key, ref_threads),
                zorder=4,
            )

    ax.set_xticks(sizes)
    ax.set_xlabel("Volume edge size", fontsize=11)
    ax.set_ylabel("Run time [s]", fontsize=11)
    ax.set_title(f"PyEDT benchmarks: {image_note}", fontsize=12.5, pad=10)
    ax.grid(True, which="major", linestyle="-", alpha=0.3)
    ax.grid(True, which="minor", linestyle="-", alpha=0.1)

    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        frameon=True,
        fontsize=9,
    )

    fig.text(
        0.5,
        0.01,
        hw_note,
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


def image_description(image, tile_shape=None):
    if image == "cube":
        return "central cube"
    t = "x".join(str(s) for s in tile_shape) if tile_shape else str(BLOBS_TILE_SIZE)
    return f"porespy blobs (periodic {t} tile)"


def main():
    parser = argparse.ArgumentParser(description="Run PyEDT benchmarks and generate doc/benchmarks.png.")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Skip running benchmarks and plot from --results-json.",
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
        help="Benchmark pyedt with sqrt_result=True (default: False).",
    )
    parser.add_argument(
        "--image",
        choices=("cube", "blobs"),
        default="cube",
        help="Test image: uint32 central cube, or porespy blobs (default: cube).",
    )
    parser.add_argument(
        "--blobs-tile",
        type=Path,
        default=None,
        help="Saved blobs tile (.npy) to tile up for --image blobs. Default: generate one with porespy.",
    )
    parser.add_argument(
        "--references",
        nargs="*",
        choices=REFERENCES,
        default=list(REFERENCES),
        help="Reference libraries to run, if installed (default: all). Pass no names to skip them.",
    )
    parser.add_argument(
        "--ndimage-max-size",
        type=int,
        default=DEFAULT_NDIMAGE_MAX_SIZE,
        help=f"Largest size to run scipy.ndimage on (default: {DEFAULT_NDIMAGE_MAX_SIZE}; 0 = no limit).",
    )
    parser.add_argument(
        "--ref-threads",
        type=int,
        default=0,
        help="Threads for the edt library (default: 0 = same as Numba's thread count).",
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
        if not (args.results_json and args.results_json.exists()):
            parser.error("--plot-only needs an existing --results-json file")
        data = json.loads(args.results_json.read_text(encoding="utf-8"))
        plot_benchmarks(
            sizes=data["sizes"],
            times=data["times"],
            output_path=args.output,
            hw_note=data["hw_note"],
            image_note=data["image_note"],
            ref_threads=data.get("ref_threads", 1),
        )
        return

    from numba import get_num_threads

    ref_threads = args.ref_threads or get_num_threads()
    tile = load_blobs_tile(args.blobs_tile) if args.image == "blobs" else None
    image_note = image_description(args.image, tile.shape if tile is not None else None)
    hw_note = (
        f"{detect_hardware_note()}   |   pyedt sqrt_result={args.sqrt}, "
        + ("single run" if args.runs == 1 else f"median of {args.runs} runs")
    )

    def save(sizes_done, times):
        if not args.results_json:
            return
        payload = {
            "sizes": sizes_done,
            "image": args.image,
            "image_note": image_note,
            "sqrt_result": args.sqrt,
            "runs": args.runs,
            "ref_threads": ref_threads,
            "hw_note": hw_note,
            "times": times,
        }
        args.results_json.parent.mkdir(parents=True, exist_ok=True)
        args.results_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    times = run_benchmarks(
        sizes=args.sizes,
        runs=args.runs,
        sqrt_result=args.sqrt,
        image=args.image,
        blobs_tile=tile,
        references=args.references,
        ndimage_max_size=args.ndimage_max_size,
        ref_threads=ref_threads,
        on_size_done=save,
    )
    if args.results_json:
        print(f"Saved results to {args.results_json}")

    plot_benchmarks(
        sizes=args.sizes,
        times=times,
        output_path=args.output,
        hw_note=hw_note,
        image_note=image_note,
        ref_threads=ref_threads,
    )


if __name__ == "__main__":
    main()
