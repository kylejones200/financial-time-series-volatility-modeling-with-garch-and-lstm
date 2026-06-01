use financial_time_series_volatility_modeling_with_garch_and_lstm_core::garch11_loglikelihood;
use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

#[pyfunction]
fn garch11_loglikelihood_py(
    returns: PyReadonlyArray1<f64>,
    omega: f64,
    alpha: f64,
    beta: f64,
) -> PyResult<f64> {
    Ok(garch11_loglikelihood(returns.as_slice()?, omega, alpha, beta))
}

#[pyfunction]
#[pyo3(signature = (returns, omega, alpha, beta, iterations=500))]
fn bench_kernel_py(
    returns: PyReadonlyArray1<f64>,
    omega: f64,
    alpha: f64,
    beta: f64,
    iterations: usize,
) -> PyResult<f64> {
    let r = returns.as_slice()?.to_vec();
    let start = std::time::Instant::now();
    for _ in 0..iterations {
        let _ = garch11_loglikelihood(&r, omega, alpha, beta);
    }
    Ok(start.elapsed().as_secs_f64())
}

#[pymodule]
fn financial_time_series_volatility_modeling_with_garch_and_lstm_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(garch11_loglikelihood_py, m)?)?;
    m.add_function(wrap_pyfunction!(bench_kernel_py, m)?)?;
    Ok(())
}
