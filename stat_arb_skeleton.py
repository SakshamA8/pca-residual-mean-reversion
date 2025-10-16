import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# --------------------------
# Data
# --------------------------
def fetch_prices(tickers, start, end):
    data = yf.download(tickers, start=start, end=end, progress=False)['Adj Close']
    data = data.dropna(axis=1)  # drop tickers with missing series
    return data

def compute_returns(prices):
    return np.log(prices).diff().dropna()

# --------------------------
# PCA market-neutral residuals
# --------------------------
def pca_residuals(returns, n_components=3):
    X = returns.values
    pca = PCA(n_components=n_components)
    top = pca.fit_transform(X)               # projections onto top components
    rec = pca.inverse_transform(top)         # reconstruction from top components
    residuals = X - rec
    resid_df = pd.DataFrame(residuals, index=returns.index, columns=returns.columns)
    return resid_df, pca

# --------------------------
# Signals from rolling z-scores
# --------------------------
def rolling_zscore(residuals, window=60):
    mu = residuals.rolling(window).mean()
    sd = residuals.rolling(window).std(ddof=0)
    z = (residuals - mu) / sd
    return z

def generate_signals(zscores, entry=1.0, exit=0.5):
    long = zscores < -entry
    short = zscores > entry
    flat = zscores.abs() < exit
    # simple stateful signals: 1 long, -1 short, 0 flat
    signals = pd.DataFrame(0, index=zscores.index, columns=zscores.columns)
    # entry
    signals[long] = 1
    signals[short] = -1
    # exit overrides
    signals[flat] = 0
    return signals.astype(float)

# --------------------------
# Portfolio construction & backtest
# --------------------------
def normalize_weights(signals, method='equal', vol_window=20, returns=None):
    # signals: -1/0/1 DataFrame
    w = signals.copy()
    if method == 'equal':
        # scale so sum(abs(w)) == 1 each day
        denom = w.abs().sum(axis=1).replace(0, np.nan)
        w = w.div(denom, axis=0).fillna(0)
    elif method == 'vol':
        # volatility scaling: inverse vol weights
        vol = returns.rolling(vol_window).std()
        inv_vol = 1 / vol
        inv_vol = inv_vol.fillna(0)
        w = w.mul(inv_vol)
        denom = w.abs().sum(axis=1).replace(0, np.nan)
        w = w.div(denom, axis=0).fillna(0)
    return w

def backtest(returns, weights):
    # daily PnL = (weights * returns).sum(axis=1)
    pnl = (weights.shift().fillna(0) * returns).sum(axis=1)  # use prev-day weights
    cum = pnl.cumsum().apply(np.exp)  # cumulative gross return approximation
    return pnl, cum

# --------------------------
# Metrics & plots
# --------------------------
def perf_stats(pnl):
    mean = pnl.mean() * 252
    vol = pnl.std() * np.sqrt(252)
    sharpe = mean / vol if vol != 0 else np.nan
    dd = drawdown(pnl.cumsum())
    mdd = dd.min()
    return {'ann_return': mean, 'ann_vol': vol, 'sharpe': sharpe, 'max_drawdown': mdd}

def drawdown(cum_returns):
    peak = cum_returns.cummax()
    dd = (cum_returns - peak) / peak
    return dd

def plot_results(cum, pnl, title='Strategy'):
    fig, ax = plt.subplots(2, 1, figsize=(10,6), sharex=True)
    ax[0].plot(cum.index, cum.values); ax[0].set_title(f'{title} - Cumulative')
    ax[1].plot(pnl.index, pnl.values); ax[1].set_title('Daily PnL')
    plt.tight_layout(); plt.show()

# --------------------------
# Example pipeline
# --------------------------
if __name__ == '__main__':
    # config
    tickers = ['AAPL','MSFT','GOOG','AMZN','FB','INTC','CSCO','ORCL','IBM','TSLA']  # replace with 50-200 tickers
    start, end = '2021-01-01', '2024-01-01'

    prices = fetch_prices(tickers, start, end)
    returns = compute_returns(prices)

    residuals, pca = pca_residuals(returns, n_components=3)
    z = rolling_zscore(residuals, window=60)
    signals = generate_signals(z, entry=1.0, exit=0.5)
    weights = normalize_weights(signals, method='equal', returns=returns)
    pnl, cum = backtest(returns, weights)

    stats = perf_stats(pnl)
    print(stats)
    plot_results(cum, pnl, title='PCA + Residual Stat Arb (skeleton)')
