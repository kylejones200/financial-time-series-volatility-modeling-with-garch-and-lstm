# Repository

Companion code for a Medium article.

## Business context

Energy markets are volatile. Prices spike on cold snaps, pipeline disruptions, and demand shocks. Utilities, traders, and risk managers need to quantify that volatility, not just describe it. The question is not where prices are headed, but how much they might move.

Two approaches dominate this problem: GARCH models, the classical econometric standard, and LSTM networks, which can capture nonlinear dynamics that GARCH misses. Both are implemented here on daily Henry Hub natural gas spot prices from FRED.

## Rust performance port

Side-by-side **Python vs Rust** implementation of the numeric hot loop — GARCH(1,1) log-likelihood. Reference PyO3 benchmark: **see `benchmark_rust.py`** on a release build (local machine; run `benchmark_rust.py` to reproduce).

| Path | Role |
|------|------|
| `src/compute_kernel.py` | Python/numpy reference kernel |
| `rust/core/` | Pure Rust library |
| `rust/py/` | PyO3 bindings |
| `rust/bench/` | Standalone CLI benchmark |
| `benchmark_rust.py` | Python vs Rust timing + correctness check |

```bash
# Rust-only CLI benchmark
cd rust && cargo run --release -p financial_time_series_volatility_modeling_with_garch_and_lstm_bench

# Python vs Rust (PyO3)
pip install maturin numpy
maturin develop --release -m rust/py/Cargo.toml
python benchmark_rust.py
```

Python ML training, solvers, and orchestration stay in Python; Rust targets the numeric hot loops. Stochastic generators validate output shapes; deterministic kernels match at tight floating-point tolerance.


## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).