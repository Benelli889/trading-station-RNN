#!/usr/bin/python3
## CCTX ##
# - https://docs.ccxt.com/docs/examples/py/binance-reload-markets
# - https://docs.ccxt.com/docs/examples/py
import ccxt
import pandas as pd
import importlib
from pathlib import Path
import indicators
importlib.reload(indicators)
import h5py
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

print(ccxt.__version__)
binance = ccxt.binance()

# fetch OHLCV data for Symbol on Binance USD-T Futures
# Binance unterstützt nur: 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w, 1M
# ----------------------
last_candles = 4
PIVOT_LEFT = 5
PIVOT_RIGHT = 5


def fetch_ohlcv_df(symbol, timeframe, limit) -> str:

    if timeframe == "15m":
        # Binance supports 5m; fetch three bars per requested 15m candle.
        raw = binance.fetch_ohlcv(symbol, timeframe=timeframe, limit=min(limit * 3 + 3, 1000))
        df_price_data = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df_price_data["timestamp"] = pd.to_datetime(df_price_data["timestamp"], unit="ms", utc=True)

        df_price_data = (
            df_price_data.set_index("timestamp")
             .resample("15min", origin="epoch")
             .agg({
                 "open": "first",
                 "high": "max",
                 "low": "min",
                 "close": "last",
                 "volume": "sum",
             })
             .dropna()
        )

        # Exclude the currently forming 15m candle
        df_price_data = df_price_data[df_price_data.index + pd.Timedelta(minutes=15) <= pd.Timestamp.now(tz="UTC")]
        # return df_price_data.tail(limit).reset_index()

    raw = binance.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df_price_data = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df_price_data["timestamp"] = pd.to_datetime(df_price_data["timestamp"], unit="ms", utc=True)

    # df_price_data = fetch_ohlcv_df(symbol, timeframe, number_candles)
    # stock_price_data = df_price_data.tail(last_candles).reset_index(drop=True)

    # def fetch_ohlcv_df(symbol, timeframe, limit):
    #     raw = binance.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    #     d = pd.DataFrame(raw, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    #     d['timestamp'] = pd.to_datetime(d['timestamp'], unit='ms', utc=True)
    #     return d


    # # stock price data
    # df_price_data = fetch_ohlcv_df(symbol, timeframe, number_candles).reset_index(drop=True)
    # stock_price_data = df_price_data.tail(last_candles).reset_index(drop=True)

    # print(len(df_price_data))
    # display(stock_price_data.tail(last_candles))

    # pivot points erkennung hochs und tiefs muster
    df_price__indicator_data = indicators.Pivot_Points(df_price_data, left=PIVOT_LEFT, right=PIVOT_RIGHT)

    # # 📉 Momentum-Oszillatoren (Früherkennung von Erschöpfung)
    # # --------------------------------------------------------

    # df_price_data["rsi"] = indicators.rsi(df_price_data)
    # df_price_data["stochastic_k"], df_price_data["stochastic_d"] = indicators.Stochastic_Oscillator(df_price_data, k_period=14, d_period=3)

    # # 📉 Momentum-Oszillatoren (Früherkennung von Erschöpfung)
    # df_price_data["macd"], df_price_data["macd_signal"] = indicators.MACD(df_price_data, fast_period=12, slow_period=26, signal_period=9)

    # # 📈 Volumenbasierte Indikatoren (Bestätigung der Bewegung)
    # # --------------------------------------------------------

    # # supertrend indicator
    # df_price_data["supertrend"], df_price_data["supertrend_direction"] = indicators.supertrend(df_price_data, period=10, mult=3.0)
        
    # # parabolic sar indicator
    # df_price_data["parabolic_sar"]  = indicators.parabolic_sar(df_price_data, step=0.02, max_step=0.2)

    # indicators.bollinger_bands(df_price_data, period=20, mult=2)

    # df_price_data["on_balance_volume"] = indicators.on_balance_volume(df_price_data)


    # Save the prepared price data and derived indicators for later training and analysis.
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # first timestamp of the data for filename
    filename = f"{df_price__indicator_data['timestamp'].iloc[0].strftime('%Y-%m-%d-%H %M')}_timestamp_df_price_data_{symbol.replace('/', '_').replace(':', '_')}_{timeframe}_{limit}"

    # df_price__indicator_data_tail = df_price__indicator_data.tail(5)
    df_price__indicator_data.to_csv(
        data_dir / f"{filename}.csv",
        index=False,
    )

    # txt file: Zusätzlich eine lesbare Tabelle
    formatted_table = df_price__indicator_data.to_string(
        index=False,
        justify="right",
        float_format=lambda value: f"{value:.8f}",
    )
    (data_dir / f"{filename}.txt").write_text(
        formatted_table + "\n",
        encoding="utf-8",
    )
    # Write in HDF5 Format
    filepath = data_dir / f"{filename}.h5"

    with h5py.File(filepath, "w") as f:
        f.attrs["symbol"] = symbol

        for col in df_price__indicator_data.columns:
            series = df_price__indicator_data[col]

            if pd.api.types.is_datetime64_any_dtype(series):
                values = (
                    series.dt.tz_convert(None)
                    .to_numpy(dtype="datetime64[ns]")
                    .astype("int64")
                )
                dataset = f.create_dataset(col, data=values)
                dataset.attrs["datetime_unit"] = "nanoseconds since Unix epoch"
            elif pd.api.types.is_numeric_dtype(series):
                f.create_dataset(col, data=series.to_numpy())
            else:
                values = series.fillna("").astype(str).to_numpy(dtype=object)
                f.create_dataset(
                    col,
                    data=values,
                    dtype=h5py.string_dtype("utf-8"),
                )

    print(f"Gespeichert: {filepath}")

    # --------------------------------------------
    # Plot the candlestick chart with volume below
    # --------------------------------------------
    
    # x = mdates.date2num(df_price__indicator_data["timestamp"].dt.tz_convert(None).dt.to_pydatetime())
    # width = 0.6 * 15 / (24 * 60)  # 60 % of one 15min candle, in days

    # Convert timestamps to matplotlib date format for plotting
    x = mdates.date2num(df_price__indicator_data["timestamp"].dt.tz_convert(None).dt.to_pydatetime())
    width = 0.6 * binance.parse_timeframe(timeframe) / 86400

    # Create the figure and axes for the candlestick and volume plots
    fig, (ax_price, ax_vol) = plt.subplots(
        2, 1, figsize=(25, 15), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    ax_price.xaxis_date()

    colors = ["tab:green" if close >= open_ else "tab:red" for open_, close in zip(df_price__indicator_data["open"], df_price__indicator_data["close"])]

    # Extract pivot highs and lows based on the pivot_lowhigh indicator and the PIVOT_RIGHT offset
    pivot_highs = df_price__indicator_data.loc[df_price__indicator_data.index[df_price__indicator_data["pivot_lowhigh"] == 1] - PIVOT_RIGHT]

    # Extract pivot lows similarly
    pivot_lows = df_price__indicator_data.loc[df_price__indicator_data.index[df_price__indicator_data["pivot_lowhigh"] == -1] - PIVOT_RIGHT]

    # ----------------------
    # plot candlestick chart
    # ----------------------

    # for xi, open, high, low, close, color in zip(x, df_price__indicator_data["open"], df_price__indicator_data["high"], df_price__indicator_data["low"], df_price__indicator_data["close"], colors):
    #     ax_price.vlines(xi, low, high, color=color, linewidth=1)
    #     ax_price.add_patch(Rectangle((xi - width / 2, min(open, close)), width, abs(close - open), color=color))
    # ax_price.autoscale_view()
    # ax_price.set(title=filename, ylabel="Price")
    # ax_price.grid(True, alpha=0.3)

    # ax_vol.bar(x, df_price__indicator_data["volume"], width=width, color=colors)
    # ax_vol.set(ylabel="Volume", xlabel="Time (UTC)")
    # ax_vol.grid(True, alpha=0.3)
    # ax_vol.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
        

    # # Plot pivot highs and lows on the price chart and indicators
    # ax_price.scatter(pivot_highs["timestamp"], pivot_highs["high"], marker="v", color="tab:red", s=100, label="Pivot high")
    # ax_price.scatter(pivot_lows["timestamp"], pivot_lows["low"], marker="^", color="tab:blue", s=100, label="Pivot low")
    # ax_price.set(title="SOL/USDT — Price & overlays (1h)", ylabel="Price")
    # ax_price.legend(loc="upper left", fontsize=8)
    # ax_price.grid(True, alpha=0.3)

    # Plot the indicators (OBV, RSI, MACD) below the price chart
    # fig, (ax_price, ax_vol, ax_obv, ax_rsi, ax_macd) = plt.subplots(
    #     5, 1, figsize=(19, 18), sharex=True,
    #     gridspec_kw={"height_ratios": [3, 1, 1, 1, 1]},
    # )

    # fig.autofmt_xdate()
    # plt.tight_layout()

    # x = mdates.date2num(df_price_data["timestamp"].dt.tz_convert(None).dt.to_pydatetime())
    # width = 0.6 * binance.parse_timeframe(timeframe) / 86400

    # fig, (ax_price, ax_vol) = plt.subplots(
    #     2, 1, figsize=(14, 9), sharex=True,
    #     gridspec_kw={"height_ratios": [3, 1]},
    # )
    # ax_price.xaxis_date()

    # colors = ["tab:green" if c >= o else "tab:red" for o, c in zip(df_price_data["open"], df_price_data["close"])]

    # ----------------------
    # plot candlestick chart
    # ----------------------
    for xi, open, high, low, close, color in zip(x, df_price__indicator_data["open"], df_price__indicator_data["high"], df_price__indicator_data["low"], df_price__indicator_data["close"], colors):
         ax_price.vlines(xi, low, high, color=color, linewidth=1)
         ax_price.add_patch(Rectangle((xi - width / 2, min(open, close)), width, abs(close - open), color=color))


    # Plot pivot highs and lows on top of the candlestick chart for better visibility
    ax_price.scatter(pivot_highs["timestamp"], pivot_highs["high"], marker="v", color="tab:red", s=100, label="Pivot high", zorder=3)
    ax_price.scatter(pivot_lows["timestamp"], pivot_lows["low"], marker="^", color="tab:blue", s=100, label="Pivot low", zorder=3)
    ax_price.legend(loc="upper left", fontsize=8)
    ax_price.autoscale_view()
    ax_price.set(title=f"{filename}", ylabel="Price")
    ax_price.grid(True, alpha=0.3)

    ax_vol.bar(x, df_price__indicator_data["volume"], width=width, color=colors)
    ax_vol.set(ylabel="Volume", xlabel="Time (UTC)")
    ax_vol.grid(True, alpha=0.3)
    ax_vol.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))

    fig.autofmt_xdate()
    plt.tight_layout()
    fig.savefig(filepath.with_suffix(".png"))
    
    return filepath