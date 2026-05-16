# Financial Time Series Volatility Modeling with GARCH and LSTM

*Classical econometrics vs. deep learning for energy price risk*

---

Energy markets are volatile. Prices spike on cold snaps, pipeline disruptions, and demand shocks. Utilities, traders, and risk managers need to quantify that volatility, not just describe it. The question is not where prices are headed, but how much they might move.

Two approaches dominate this problem: GARCH models, the classical econometric standard, and LSTM networks, which can capture nonlinear dynamics that GARCH misses. Both are implemented here on daily Henry Hub natural gas spot prices from FRED.

## Why Volatility Matters

A point forecast is useful but incomplete. "Natural gas will be $3.20/MMBtu next month" tells you a direction. It does not tell you the uncertainty around that number. Value at Risk, option pricing, and hedging decisions all require a model of how much prices can move, not just where they land.

Volatility is not constant. It clusters: large moves follow large moves. GARCH was built specifically for this. An LSTM can learn the same clustering pattern from data, without requiring a parametric specification.

## The Data

Returns are calculated as log differences of daily Henry Hub natural gas spot prices (`DHHNGSP` on FRED, dollars per MMBtu). No API key is required—`pandas_datareader` pulls the series directly:

```python
import numpy as np
import pandas_datareader.data as web

prices = web.DataReader("DHHNGSP", "fred", start="2010-01-01").squeeze("columns").dropna()
returns = np.log(prices / prices.shift(1)).dropna() * 100  # in percent
```

Set `data.source: parquet` in `config.yaml` to use the bundled annual EIA file instead.

Log returns are stationary and approximately normally distributed, which is what GARCH requires and makes LSTM training more stable.

## GARCH(1,1)

GARCH(1,1) models today's variance as a function of yesterday's squared return (the ARCH term) and yesterday's variance (the GARCH term):

```
σ²_t = ω + α · ε²_{t-1} + β · σ²_{t-1}
```

```python
from arch import arch_model

model = arch_model(returns, vol='Garch', p=1, q=1, dist='normal')
result = model.fit(disp='off')
print(result.summary())

conditional_vol = result.conditional_volatility
```

Three things to check in the output:

- **α + β:** volatility persistence. Values near 1.0 mean long-memory volatility, common in energy markets.
- **ω:** the long-run variance floor. As α + β approaches 1, the long-run mean variance approaches ω / (1 - α - β).
- **Residual diagnostics:** plot squared standardized residuals. Remaining autocorrelation means the model is misspecified.

A typical fit on energy data shows α ≈ 0.15, β ≈ 0.80. Persistence of 0.95 means shocks take roughly 20 periods to decay to half their original impact.

## Handling Asymmetric Shocks

Standard GARCH treats positive and negative shocks the same way. Price drops, in practice, spike volatility harder than equivalent price increases. GJR-GARCH adds an asymmetry term to account for this. The Student-t distribution handles fat tails that are common in energy returns, where extreme moves are more frequent than a normal distribution predicts:

```python
gjr_model = arch_model(returns, vol='Garch', p=1, o=1, q=1, dist='t')
gjr_result = gjr_model.fit(disp='off')
```

## LSTM

An LSTM does not specify a parametric variance equation. The network learns the relationship between past returns and future volatility directly from data. Squared returns serve as a simple proxy for realized variance:

```python
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

def make_sequences(series, n_lags=20):
    X, y = [], []
    for i in range(n_lags, len(series)):
        X.append(series[i - n_lags:i])
        y.append(series[i] ** 2)
    return np.array(X), np.array(y)

scaler = MinMaxScaler()
scaled = scaler.fit_transform(returns.values.reshape(-1, 1)).flatten()
X, y = make_sequences(scaled, n_lags=20)

model = tf.keras.Sequential([
    tf.keras.layers.LSTM(64, input_shape=(20, 1), return_sequences=True),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X[..., np.newaxis], y, epochs=50, batch_size=32, validation_split=0.2, verbose=0)
```

## Comparison

| Model | Strengths | Weaknesses |
|---|---|---|
| GARCH(1,1) | Interpretable, fast, testable assumptions | Parametric form, symmetric shocks only |
| GJR-GARCH | Asymmetric shocks, fat tails | Still parametric, sensitive to distribution choice |
| LSTM | No structural assumption, captures nonlinear patterns | Opaque, needs more data, harder to calibrate |

Start with GARCH. Its assumptions are testable and it runs fast. If the ARCH LM test on residuals rejects after fitting, move to GJR-GARCH with Student-t errors. Bring in LSTM only when substantial nonlinear structure remains after that and you have several hundred or more observations to train on.

## Risk Management

A volatility forecast feeds directly into risk metrics.

**Value at Risk** is the loss not exceeded with probability p:

```python
from scipy import stats

vol_forecast = result.forecast(horizon=1).variance.iloc[-1, 0] ** 0.5
var_95 = returns.mean() - stats.norm.ppf(0.95) * vol_forecast
print(f"1-day 95% VaR: {var_95:.3f}%")
```

**Expected Shortfall** is the average loss beyond the VaR threshold, a more complete picture of tail risk:

```python
es_95 = returns.mean() - (stats.norm.pdf(stats.norm.ppf(0.95)) / 0.05) * vol_forecast
```

**Hedge ratios** scale with forecast volatility. Higher forecast volatility means a larger hedge position to hold constant dollar risk exposure.

---

GARCH is not old-fashioned. It is interpretable, fast, and its assumptions are testable in a way that LSTM's are not. The ARCH LM test tells you directly whether the model captured the volatility dynamics. LSTM gives you no equivalent diagnostic. That is not a minor difference.
