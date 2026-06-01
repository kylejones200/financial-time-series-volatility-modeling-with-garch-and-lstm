//! GARCH(1,1) log-likelihood accumulation (Gaussian innovations).

pub fn garch11_loglikelihood(returns: &[f64], omega: f64, alpha: f64, beta: f64) -> f64 {
    let h = crate::garch11_variance(returns, omega, alpha, beta);
    let mut ll = 0.0;
    for (r, &ht) in returns.iter().zip(h.iter()) {
        let ht = ht.max(1e-12);
        ll += -0.5 * (ht.ln() + r * r / ht);
    }
    ll
}

pub fn garch11_variance(returns: &[f64], omega: f64, alpha: f64, beta: f64) -> Vec<f64> {
    let n = returns.len();
    if n == 0 {
        return vec![];
    }
    let mut h = vec![0.0; n];
    h[0] = returns[0] * returns[0];
    for t in 1..n {
        let r = returns[t - 1];
        h[t] = omega + alpha * r * r + beta * h[t - 1];
    }
    h
}
