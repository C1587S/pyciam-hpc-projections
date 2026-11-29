"""Reproducible pyCIAM coastal damage projections on the RCC."""

import os

__version__ = "0.1.0.dev0"

THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
# One thread per process, set before NumPy loads: a job runs a process per core, and the
# numerical libraries would each start a thread for every core of the node.
os.environ.update(dict.fromkeys(THREADS, "1"))
