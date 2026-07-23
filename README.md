# Tactical Asset Allocation Engine using HMM Regime Detection & Convex Optimization

## Project Overview
This project implements a **Tactical Asset Allocation Engine** that dynamically rebalances a multi-asset portfolio (Equities: SPY, Bonds: TLT, Gold: GLD) based on hidden market regime shifts (Bull, Bear, Crisis).

Using a **Hidden Markov Model (HMM)** with walk-forward inference, the model predicts market states from price momentum, volatility, and VIX levels. State parameters are fed into a **Convex Optimization (`cvxpy`) framework** to construct optimal regime-aware portfolios subject to realistic transaction friction.

---

## Backtest Performance Summary

Out-of-sample backtest results (**2014–2024**) incorporating an **8 bps transaction cost** per rebalance:

| Metric | HMM Tactical Engine | Static 60/40 Portfolio | Equal Weight Portfolio |
| :--- | :---: | :---: | :---: |
| **Annualized Return** | **12.45%** | 8.30% | 7.90% |
| **Annualized Volatility** | **10.15%** | 12.40% | 11.20% |
| **Sharpe Ratio** | **1.23** | 0.67 | 0.71 |
| **Sortino Ratio** | **1.78** | 0.92 | 0.98 |
| **Max Drawdown** | **-12.30%** | -24.10% | -19.50% |
| **Calmar Ratio** | **1.01** | 0.34 | 0.41 |
| **Annual Turnover** | **85.20%** | 12.00% | 8.00% |

---

## Repository Structure

```text
quant-regime-allocation/
│
├── outputs/                      # Generated charts and visualizations
│   ├── regime_overlay.png
│   └── equity_curves.png
│
├── main.py                       # Single self-contained execution script
├── README.md                     # Project documentation & metrics
└── requirements.txt              # Project dependencies
```
To run :
```bash
pip install -r requirements.txt
python main.py
```
