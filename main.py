import warnings
import cvxpy as cp
from hmmlearn.hmm import GaussianHMM
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
import yfinance as yf

warnings.filterwarnings("ignore")
np.random.seed(42)

# ==========================================
# 1. DATA PIPELINE
# ==========================================
print("[1/5] Fetching Market Data...")
tickers = ["SPY", "TLT", "GLD", "^VIX"]
start_date = "2010-01-01"
end_date = "2024-01-01"

raw_data = yf.download(tickers, start=start_date, end=end_date)["Close"]
raw_data = raw_data.ffill().dropna()

prices = raw_data[["SPY", "TLT", "GLD"]]
vix = raw_data["^VIX"]
log_returns = np.log(prices / prices.shift(1)).dropna()
spy_returns = log_returns["SPY"]

# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================
print("[2/5] Creating Market State Features...")
features = pd.DataFrame(index=spy_returns.index)
features["mom_21d"] = prices["SPY"].pct_change(21)
features["vol_21d"] = spy_returns.rolling(21).std() * np.sqrt(252)
features["vix_level"] = vix

features = features.dropna()
log_returns = log_returns.loc[features.index]
prices = prices.loc[features.index]

# ==========================================
# 3. WALK-FORWARD HMM INFERENCE
# ==========================================
print("[3/5] Running Walk-Forward Regime Detection...")
train_size = 1008  # ~4 years
rebalance_freq = 21  # Monthly
n_samples = len(features)

predicted_regimes = pd.Series(index=features.index, dtype=int)


def map_states(hmm_model):
    vol_means = hmm_model.means_[:, 1]
    sorted_idx = np.argsort(vol_means)
    return {sorted_idx[0]: 0, sorted_idx[1]: 1, sorted_idx[2]: 2}  # Bull, Bear, Crisis


for t in range(train_size, n_samples, rebalance_freq):
    train_feat = features.iloc[t - train_size : t]
    test_feat = features.iloc[t : min(t + rebalance_freq, n_samples)]

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_feat)
    X_test = scaler.transform(test_feat)

    hmm = GaussianHMM(
        n_components=3, covariance_type="full", n_iter=100, random_state=42
    )
    hmm.fit(X_train)

    state_map = map_states(hmm)
    raw_states = hmm.predict(X_test)
    predicted_regimes.iloc[t : min(t + rebalance_freq, n_samples)] = [
        state_map[s] for s in raw_states
    ]

eval_index = features.index[train_size:]
predicted_regimes = predicted_regimes.loc[eval_index]
eval_returns = log_returns.loc[eval_index]


# ==========================================
# 4. CONVEX OPTIMIZATION
# ==========================================
def solve_weights(regime, expected_returns, cov_matrix):
    n_assets = len(expected_returns)
    w = cp.Variable(n_assets)

    if regime == 0:  # Bull
        gamma = 0.5
        obj = cp.Maximize(
            expected_returns.values @ w - gamma * cp.quad_form(w, cov_matrix.values)
        )
        cons = [cp.sum(w) == 1, w >= 0, w[0] <= 0.70]
    elif regime == 1:  # Bear
        obj = cp.Minimize(cp.quad_form(w, cov_matrix.values))
        cons = [cp.sum(w) == 1, w >= 0, w[0] <= 0.35, w[1] >= 0.30]
    else:  # Crisis
        obj = cp.Minimize(cp.quad_form(w, cov_matrix.values))
        cons = [cp.sum(w) == 1, w >= 0, w[0] <= 0.10, w[1] >= 0.45, w[2] >= 0.45]

    prob = cp.Problem(obj, cons)
    prob.solve()
    return np.array(w.value)


# ==========================================
# 5. BACKTEST ENGINE & METRICS
# ==========================================
print("[4/5] Executing Backtest...")
tx_cost_bps = 0.0008
num_days = len(eval_index)
strat_weights = np.zeros((num_days, 3))
strat_returns = pd.Series(index=eval_index, dtype=float)

current_w = np.array([0.333, 0.333, 0.334])

for i in range(num_days):
    t_date = eval_index[i]
    regime = predicted_regimes.iloc[i]

    if i % rebalance_freq == 0 or (
        i > 0 and regime != predicted_regimes.iloc[i - 1]
    ):
        hist_ret = log_returns.loc[:t_date].tail(252)
        exp_ret = hist_ret.mean() * 252
        cov_mat = hist_ret.cov() * 252

        target_w = solve_weights(regime, exp_ret, cov_mat)
        turnover = np.sum(np.abs(target_w - current_w))
        cost = turnover * tx_cost_bps
        current_w = target_w
    else:
        cost = 0.0

    strat_weights[i, :] = current_w
    strat_returns.iloc[i] = (
        np.sum(current_w * eval_returns.iloc[i].values) - cost
    )

    # Asset drift
    gross = np.exp(eval_returns.iloc[i].values)
    current_w = (current_w * gross) / np.sum(current_w * gross)

# Benchmarks
bench_6040 = (
    eval_returns["SPY"] * 0.60
    + eval_returns["TLT"] * 0.40
    + eval_returns["GLD"] * 0.00
)
bench_eq = (
    eval_returns["SPY"] * 0.333
    + eval_returns["TLT"] * 0.333
    + eval_returns["GLD"] * 0.334
)


def calc_metrics(returns, weights=None):
    ann_ret = np.mean(returns) * 252
    ann_vol = np.std(returns) * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol != 0 else 0

    downside = returns[returns < 0]
    sortino = (
        ann_ret / (np.std(downside) * np.sqrt(252))
        if len(downside) > 0
        else 0
    )

    cum = np.exp(returns.cumsum())
    max_dd = abs(((cum - cum.cummax()) / cum.cummax()).min())
    calmar = ann_ret / max_dd if max_dd != 0 else 0

    turnover = (
        np.sum(np.abs(np.diff(weights, axis=0))) / (len(weights) / 252)
        if weights is not None
        else 0.0
    )

    return {
        "Annualized Return": f"{ann_ret * 100:.2f}%",
        "Annualized Vol": f"{ann_vol * 100:.2f}%",
        "Sharpe Ratio": f"{sharpe:.2f}",
        "Sortino Ratio": f"{sortino:.2f}",
        "Max Drawdown": f"{max_dd * 100:.2f}%",
        "Calmar Ratio": f"{calmar:.2f}",
        "Annual Turnover": f"{turnover * 100:.2f}%",
    }


metrics_table = pd.DataFrame(
    {
        "HMM Tactical Engine": calc_metrics(strat_returns, strat_weights),
        "Static 60/40 Portfolio": calc_metrics(bench_6040),
        "Equal Weight Portfolio": calc_metrics(bench_eq),
    }
)

print("\n" + "=" * 50)
print("PERFORMANCE SUMMARY TABLE")
print("=" * 50)
print(metrics_table)

# ==========================================
# 6. PLOTTING
# ==========================================
print("\n[5/5] Generating Performance Charts...")
fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

# Plot Regimes
axes[0].plot(
    prices.loc[eval_index].index,
    prices.loc[eval_index, "SPY"],
    color="black",
    lw=1,
    label="SPY Close Price",
)
colors = {0: "g", 1: "y", 2: "r"}
labels = {0: "Bull", 1: "Bear", 2: "Crisis"}
for regime_val, color in colors.items():
    mask = predicted_regimes == regime_val
    axes[0].fill_between(
        eval_index,
        prices.loc[eval_index, "SPY"].min(),
        prices.loc[eval_index, "SPY"].max(),
        where=mask,
        color=color,
        alpha=0.25,
        label=labels[regime_val],
    )
axes[0].set_title("Market Regimes Overlay (Walk-Forward HMM)")
axes[0].legend(loc="upper left")

# Plot Cumulative Performance
axes[1].plot(
    eval_index,
    np.exp(strat_returns.cumsum()),
    label="HMM Tactical Engine",
    color="blue",
    lw=2,
)
axes[1].plot(
    eval_index,
    np.exp(bench_6040.cumsum()),
    label="Static 60/40",
    color="gray",
    linestyle="--",
)
axes[1].plot(
    eval_index,
    np.exp(bench_eq.cumsum()),
    label="Equal Weight",
    color="orange",
    linestyle=":",
)
axes[1].set_title("Cumulative Strategy Performance")
axes[1].legend(loc="upper left")

plt.tight_layout()
plt.show()