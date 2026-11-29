#!/usr/bin/env python3
"""Time the Python GARCH(1,1) likelihood kernel against the optional Rust build."""

from __future__ import annotations

import logging
import sys
import time

import numpy as np

from volatility_modeling.kernel import compute_garch11_loglikelihood

N_RETURNS = 2000  # length of the synthetic return series
RETURN_STEP = 0.001  # radians between consecutive sine samples
RETURN_SCALE = 0.01  # amplitude of the synthetic returns (fraction)
PARAMS = (1e-6, 0.1, 0.85)  # omega, alpha, beta used for timing
PYTHON_ITERATIONS = 200  # likelihood evaluations timed in Python
RUST_ITERATIONS = 500  # likelihood evaluations timed in Rust
TOLERANCE = 1e-10  # relative tolerance for the Python/Rust agreement check
BUILD_COMMAND = "uv pip install maturin && uv run maturin develop -r -m rust/py/Cargo.toml"
RUST_MODULE = "financial_time_series_volatility_modeling_with_garch_and_lstm_rs"

logger = logging.getLogger(__name__)


def time_python_kernel(returns: np.ndarray, iterations: int) -> float:
    """Return seconds per ``iterations`` evaluations of the Python kernel.

    Args:
        returns: Synthetic returns.
        iterations: Number of evaluations.

    Returns:
        Elapsed wall time (seconds).
    """
    start = time.perf_counter()
    for _ in range(iterations):
        compute_garch11_loglikelihood(returns, *PARAMS)
    return time.perf_counter() - start


def main() -> int:
    """Benchmark both kernels and check they agree.

    Returns:
        Process exit code.
    """
    returns = np.ascontiguousarray(np.sin(np.arange(N_RETURNS) * RETURN_STEP) * RETURN_SCALE)
    python_s = time_python_kernel(returns, PYTHON_ITERATIONS)
    try:
        rust = __import__(RUST_MODULE)
    except ImportError:
        logger.info(
            "Build: uv pip install maturin && uv run maturin develop -r -m rust/py/Cargo.toml"
        )
        logger.info("Python %.3fs (%d iterations)", python_s, PYTHON_ITERATIONS)
        return 0
    rust_s = rust.bench_kernel_py(returns, *PARAMS, RUST_ITERATIONS)
    logger.info(
        "Python %.3fs (%d iterations)  Rust %.3fs (%d iterations)",
        python_s,
        PYTHON_ITERATIONS,
        rust_s,
        RUST_ITERATIONS,
    )
    np.testing.assert_allclose(
        compute_garch11_loglikelihood(returns, *PARAMS),
        rust.garch11_loglikelihood_py(returns, *PARAMS),
        rtol=TOLERANCE,
    )
    logger.info("Correctness: OK")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    raise SystemExit(main())
