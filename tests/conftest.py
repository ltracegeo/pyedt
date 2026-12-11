"""Stop the test run, with an explanation, when CUDA can't be used.

Most tests check the GPU methods against the CPU method, so the suite needs a
working CUDA GPU.
"""
import numpy as np
import pytest
from numba import cuda


def _cuda_problem():
    """Return why numba can't run CUDA kernels here, or None if it can."""
    if not cuda.is_available():
        return "numba found no usable CUDA GPU"
    try:
        @cuda.jit
        def probe(out):
            out[0] = 1

        out = cuda.device_array(1, dtype=np.int32)
        probe[1, 1](out)
        cuda.synchronize()
    except Exception as exc:
        details = " / ".join(line.strip() for line in str(exc).splitlines() if line.strip())[:300]
        return (
            f"numba can't compile or run a CUDA kernel ({type(exc).__name__}: {details}). "
            "If the error mentions NVVM or an IR version mismatch, point the CUDA_HOME "
            "environment variable at a CUDA toolkit your numba version supports"
        )
    return None


@pytest.fixture(scope="session", autouse=True)
def require_cuda():
    problem = _cuda_problem()
    if problem:
        pytest.exit(f"pyedt's test suite needs a working CUDA GPU, and {problem}.", returncode=pytest.ExitCode.USAGE_ERROR)
