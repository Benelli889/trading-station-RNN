import numpy as np
import pandas as pd


# 📉 Momentum-Oszillatoren (Früherkennung von Erschöpfung)

def rsi(d, period=14):
    delta = d['close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def Stochastic_Oscillator(d, k_period=14, d_period=3):
    low_min = d['low'].rolling(k_period).min()
    high_max = d['high'].rolling(k_period).max()
    k = 100 * (d['close'] - low_min) / (high_max - low_min)
    d_line = k.rolling(d_period).mean()
    return k, d_line

def MACD(d, fast_period=12, slow_period=26, signal_period=9):
    fast_ema = d['close'].ewm(span=fast_period, adjust=False).mean()
    slow_ema = d['close'].ewm(span=slow_period, adjust=False).mean()
    macd = fast_ema - slow_ema
    signal = macd.ewm(span=signal_period, adjust=False).mean()
    return macd, signal


# 📈 Volumenbasierte Indikatoren (Bestätigung der Bewegung)

# Pivot-Points high low
def Pivot_Points(df_price_data, left=5, right=5):
    if not isinstance(left, (int, np.integer)) or not isinstance(right, (int, np.integer)) or left < 0 or right < 0:
        raise ValueError("left and right must be non-negative integers")

    # Pine confirms the pivot after `right` bars; ties favor the latest bar.
    high, low = df_price_data["high"], df_price_data["low"]
    candidate_high, candidate_low = high.shift(right), low.shift(right)
    pivot_high, pivot_low = candidate_high.notna(), candidate_low.notna()
    if left:
        pivot_high &= candidate_high.ge(high.shift(right + 1).rolling(left).max())
        pivot_low &= candidate_low.le(low.shift(right + 1).rolling(left).min())
    if right:
        pivot_high &= candidate_high.gt(high.rolling(right).max())
        pivot_low &= candidate_low.lt(low.rolling(right).min())
    df_price_data["pivot_lowhigh"] = np.select(
        [pivot_high, pivot_low],
        [1, -1],
        default=0,
    )
    return df_price_data


def rma(s, n):
    # Wilder-Glättung (wie TradingView)
    return s.ewm(alpha=1 / n, adjust=False).mean()

def true_range(d):
    pc = d['close'].shift()
    return pd.concat([d['high'] - d['low'], (d['high'] - pc).abs(), (d['low'] - pc).abs()], axis=1).max(axis=1)

def supertrend(d, period=10, mult=3.0):
    atr = rma(true_range(d), period)
    hl2 = (d['high'] + d['low']) / 2
    upper, lower = (hl2 + mult * atr).to_numpy().copy(), (hl2 - mult * atr).to_numpy().copy()
    close = d['close'].to_numpy()
    st, direction = np.full(len(d), np.nan), np.ones(len(d), dtype=int)
    for i in range(1, len(d)):
        if np.isnan(upper[i]) or np.isnan(upper[i - 1]):
            continue
        if upper[i] > upper[i - 1] and close[i - 1] <= upper[i - 1]:
            upper[i] = upper[i - 1]
        if lower[i] < lower[i - 1] and close[i - 1] >= lower[i - 1]:
            lower[i] = lower[i - 1]
        if direction[i - 1] == 1 and close[i] < lower[i]:
            direction[i] = -1
        elif direction[i - 1] == -1 and close[i] > upper[i]:
            direction[i] = 1
        else:
            direction[i] = direction[i - 1]
        st[i] = lower[i] if direction[i] == 1 else upper[i]
    return pd.Series(st, index=d.index), pd.Series(direction, index=d.index)


def parabolic_sar(d, step=0.02, max_step=0.2):
    high, low = d['high'].to_numpy(), d['low'].to_numpy()
    sar = np.zeros(len(d))
    long, af, ep = True, step, high[0]
    sar[0] = low[0]
    for i in range(1, len(d)):
        sar[i] = sar[i - 1] + af * (ep - sar[i - 1])
        if long:
            sar[i] = min(sar[i], low[i - 1], low[max(i - 2, 0)])
            if low[i] < sar[i]:
                long, sar[i], ep, af = False, ep, low[i], step
            elif high[i] > ep:
                ep, af = high[i], min(af + step, max_step)
        else:
            sar[i] = max(sar[i], high[i - 1], high[max(i - 2, 0)])
            if high[i] > sar[i]:
                long, sar[i], ep, af = True, ep, high[i], step
            elif low[i] < ep:
                ep, af = low[i], min(af + step, max_step)
    return pd.Series(sar, index=d.index)


# ------------------------------------
# 3.) Volatilitäts - Indikatoren
# ------------------------------------
def bollinger_bands(d, period=20, mult=2):
    c = d['close']
    d['bb_mid'] = c.rolling(period).mean()
    std = c.rolling(period).std(ddof=0)
    d['bb_upper'], d['bb_lower'] = d['bb_mid'] + mult * std, d['bb_mid'] - mult * std


# ------------------------------------
# 4.) Volumen - Indikatoren
# ------------------------------------
def on_balance_volume(d):
    obv = np.zeros(len(d))
    for i in range(1, len(d)):
        if d['close'].iloc[i] > d['close'].iloc[i - 1]:
            obv[i] = obv[i - 1] + d['volume'].iloc[i]
        elif d['close'].iloc[i] < d['close'].iloc[i - 1]:
            obv[i] = obv[i - 1] - d['volume'].iloc[i]
        else:
            obv[i] = obv[i - 1]
    return pd.Series(obv, index=d.index)