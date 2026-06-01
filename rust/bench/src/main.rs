use financial_time_series_volatility_modeling_with_garch_and_lstm_core::garch11_loglikelihood;

fn main() {
    let r: Vec<f64> = (0..2000).map(|i| (i as f64 * 0.001).sin() * 0.01).collect();
    for _ in 0..500 {
        let _ = garch11_loglikelihood(&r, 1e-6, 0.1, 0.85);
    }
}
