# Financial Time Series Volatility Modeling with GARCH and LSTM

*Comparing classical and deep learning approaches to energy price risk*

---

Energy markets are volatile. Prices spike on cold snaps, pipeline disruptions, and demand shocks. Utilities, traders, and risk managers need to quantify that volatility — not just describe it qualitatively, but forecast how much prices might swing over the next week or month.

Two approaches dominate this problem: GARCH models, which are the classical econometric standard, and LSTM networks, which capture nonlinear dynamics that GARCH misses. This article implements both on Oklahoma energy price data and compares their strengths.

## Why Volatility Modeling Matters

A point forecast — "natural gas will be $3.20/MMBtu next month" — is useful but incomplete. Risk managers need to know the uncertainty around that forecast. Value at Risk (VaR), option pricing, and hedging decisions all require a model of how much prices can move, not just where they are headed.

Volatility is not constant. It clusters: high-volatility periods follow high-volatility periods. GARCH was built specifically to model this. LSTM can learn the same clustering pattern from data, without specifying the functional form.

## The Data

We use energy price data derived from Oklahoma production and consumption records. Returns are calculated as log differences:

```python
import numpy as np
import pandas as pd

prices = pd.read_parquet("pr_OK.parquet")["value"]
returns = np.log(prices / prices.shift(1)).dropna() * 100  # in percent
```

Log returns are stationary and approximately normally distributed — a requirement for GARCH and a useful property for LSTM training.

## GARCH(1,1): The Econometric Standard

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

Key outputs to check:
- **α + β** — volatility persistence. Values near 1.0 indicate long-memory volatility, common in energy markets.
- **ω** — the long-run variance floor. As α + β → 1, the long-run mean variance approaches ω / (1 - α - β).
- **Residual diagnostics** — plot squared standardized residuals. If ARCH effects remain, the model is misspecified.

For energy data, a typical GARCH(1,1) fit might show α ≈ 0.15, β ≈ 0.80, giving persistence of 0.95 — shocks take roughly 20 periods to decay to half their original impact.

## GARCH Extensions for Asymmetry

Standard GARCH treats positive and negative shocks symmetrically. In practice, price drops often spike volatility more than price increases. GJR-GARCH adds an asymmetry term:

```python
gjr_model = arch_model(returns, vol='Garch', p=1, o=1, q=1, dist='t')
gjr_result = gjr_model.fit(disp='off')
```

Using a Student-t distribution (`dist='t'`) instead of normal handles the fat tails common in energy returns — extreme moves are more frequent than a normal distribution predicts.

## LSTM for Volatility Prediction

LSTM models volatility differently: instead of specifying a parametric variance equation, the network learns the relationship between past returns and future volatility from data.

Use squared returns as the volatility target (a simple proxy for realized variance):

```python
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler

# Create sequences: past n returns → next period's squared return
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
    LSTM(64, input_shape=(20, 1), return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X[..., np.newaxis], y, epochs=50, batch_size=32, validation_split=0.2, verbose=0)
```

## Comparison

| Model | Strengths | Weaknesses |
|---|---|---|
| GARCH(1,1) | Interpretable, fast, well-understood uncertainty | Assumes parametric variance form, symmetric shocks |
| GJR-GARCH | Handles asymmetric shocks, fat tails | Still parametric, sensitive to distribution choice |
| LSTM | Captures nonlinear patterns, no structural assumption | Black box, needs more data, harder to calibrate |

In practice: **start with GARCH**. It is fast to fit, has well-understood uncertainty properties, and its assumptions are testable (ARCH LM test on residuals). Move to LSTM when residual ARCH effects remain after GARCH, when you have enough data for training (at least several hundred observations), and when nonlinear structure is visible in the autocorrelation of squared residuals.

## Risk Management Applications

Once you have a volatility forecast, you can compute:

**Value at Risk (VaR)** — the loss not exceeded with probability p over horizon h:

```python
from scipy import stats

vol_forecast = result.forecast(horizon=1).variance.iloc[-1, 0] ** 0.5
var_95 = returns.mean() - stats.norm.ppf(0.95) * vol_forecast
print(f"1-day 95% VaR: {var_95:.3f}%")
```

**Expected Shortfall (ES)** — the average loss beyond the VaR threshold, which gives a fuller picture of tail risk:

```python
es_95 = returns.mean() - (stats.norm.pdf(stats.norm.ppf(0.95)) / 0.05) * vol_forecast
```

**Portfolio hedging** — a volatility forecast informs how much of a position to hedge. Higher forecast volatility → larger hedge ratio to maintain constant dollar risk exposure.

## Key Takeaways

GARCH is not old-fashioned. It is interpretable, fast, and its assumptions are testable in a way that LSTM's are not. The ARCH LM test on residuals tells you directly whether the model captured the volatility dynamics — you get a clear signal when to upgrade. LSTM gives you no equivalent diagnostic.

The practical workflow: fit GARCH(1,1), run the ARCH LM test on squared standardized residuals. If the test rejects — there are still autocorrelated residuals — try GJR-GARCH with Student-t errors. If substantial nonlinear structure persists after that, then bring in LSTM. Most energy time series do not require the LSTM step. The ones that do tend to have structural breaks, multiple regime-switching dynamics, or highly nonlinear relationships to external drivers like weather or geopolitical events.
