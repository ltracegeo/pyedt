[![](https://badge.fury.io/py/pyedt.svg)](https://pypi.python.org/pypi/pyedt)

# pyedt
Python Euclidian distance transform with numba and cuda

## Installation

```
pip install pyedt
```

Optional extras: `pyedt[benchmark]` adds matplotlib and scipy for `run_benchmark`, and `pyedt[test]` adds what the test suite needs.

## Usage

```python
import numpy as np
import pyedt

image = np.zeros((200, 200, 200), dtype=np.uint8)
image[50:150, 50:150, 50:150] = 1

distances = pyedt.edt(image)                      # float32 distance to the nearest zero voxel
squared = pyedt.edt(image, sqrt_result=False)     # uint32 squared distances
scaled = pyedt.edt(image, scale=(0.5, 0.5, 2.0))  # voxel spacing per axis
on_gpu = pyedt.edt(image, force_method="gpu")     # needs CUDA
```

Non-zero voxels are foreground: each gets the distance to the nearest zero voxel, and zero voxels get 0. 2D and 3D arrays of any numeric or bool dtype are accepted.

Main options of `pyedt.edt` (its docstring describes all of them):
 * `force_method` - `"cpu"` (default), `"gpu"` (whole image on the GPU) or `"gpu-split"` (image sent to the GPU in pieces, for images larger than GPU memory)
 * `sqrt_result` - `True` (default) returns float32 distances; `False` returns squared distances (uint32, or float32 when `scale` is given)
 * `scale` - voxel spacing: one number, or one per axis in array axis order
 * `closed_border` - treat everything outside the image as background
 * `multilabel` - treat values as labels, and measure to the nearest voxel with a different label

For images too large for RAM, `pyedt.edt_cpu_in_disk(input_path, output_path)` (experimental) memory-maps a TIFF and writes the result to a new TIFF, processing it in pieces (`n_splits` per axis) so that neither image is loaded whole.

### GPU requirements

The GPU methods need an NVIDIA GPU and a CUDA toolkit that your numba version supports (see numba's CUDA installation docs; recent numba versions provide CUDA support through the separate `numba-cuda` package). If numba finds a toolkit that is too new for it, compiling fails with `NVVM_ERROR_IR_VERSION_MISMATCH`: point the `CUDA_HOME` environment variable at a toolkit it supports.

![Benchmarks](https://raw.githubusercontent.com/ltracegeo/pyedt/v1.0.0/doc/benchmarks.png)

Legend
 * cpu - PyEDT running on cpu only
 * gpu - PyEDT running with CUDA, sending the whole image to the GPU
 * gpu-split (n segments) - PyEDT running with CUDA, the image is split in n^2 prisms and processed one at a time in the GPU
 * dashed lines - reference libraries: scipy.ndimage (distance_transform_edt), SimpleITK (SignedMaurerDistanceMap) and edt
 
Benchmark executed on a Windows 11 machine with 128 GB of RAM, an AMD Ryzen 9 7950X CPU (16 cores, 32 threads) and a GeForce RTX 3090 Ti GPU (24 GB), on a porespy blobs image (`python doc/generate_benchmarks.py --image blobs`). scipy.ndimage was only run up to 1000^3, and edt ran with 32 threads.

The methods used were developed based on modifications over the work published by Felzenszwalb and Huttenlocher[1].

[1]Pedro F. Felzenszwalb and Daniel P. Huttenlocher. Distance Transforms of Sampled Functions. Theory of Computing, 8(19):415-428, 2012. DOI: 10.4086/toc.2012.v008a019 (https://doi.org/10.4086/toc.2012.v008a019)
