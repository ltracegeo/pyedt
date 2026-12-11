[![](https://badge.fury.io/py/pyedt.svg)](https://pypi.python.org/pypi/pyedt)

# pyedt
Python Euclidian distance transform with numba and cuda

## Installation

```
pip install pyedt
```

Optional extras: `pyedt[benchmark]` adds matplotlib and scipy for `run_benchmark`, and `pyedt[test]` adds what the test suite needs.

![Benchmarks](https://raw.githubusercontent.com/ltracegeo/pyedt/v1.0.0/doc/benchmarks.png)

Legend
 * cpu - PyEDT running on cpu only
 * gpu - PyEDT running with CUDA, sending the whole image to the GPU
 * gpu-split (n segments) - PyEDT running with CUDA, the image is split in n^2 prisms and processed one at a time in the GPU
 * dashed lines - reference libraries: scipy.ndimage (distance_transform_edt), SimpleITK (SignedMaurerDistanceMap) and edt
 
Benchmark executed on a Windows 11 machine with 128 GB of RAM, an AMD Ryzen 9 7950X CPU (16 cores, 32 threads) and a GeForce RTX 3090 Ti GPU (24 GB), on a porespy blobs image (`python doc/generate_benchmarks.py --image blobs`). scipy.ndimage was only run up to 1000^3, and edt ran with 32 threads.

The methods used were developed based on modifications over the work published by Felzenszwalb and Huttenlocher[1].

[1]Pedro F. Felzenszwalb and Daniel P. Huttenlocher. Distance Transforms of Sampled Functions. Theory of Computing, 8(19):415-428, 2012. DOI: 10.4086/toc.2012.v008a019 (https://doi.org/10.4086/toc.2012.v008a019)
