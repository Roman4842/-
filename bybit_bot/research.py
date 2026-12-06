"""Порівняння варіантів стратегії з розбивкою по роках.

python research.py
"""
from __future__ import annotations

import pandas as pd

from backtest import load_csv
from portfolio import Sleeve, ensemble, run_multi
from strategy import Params

CORE = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
ALL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT", "LINKUSDT"]
BASE = Params(entry_len=30, exit_len=20, trend_len=50, stop_atr=3.0, risk_per_trade=0.02)


def load(symbols):
    return {s: load_csv(f"data/{s}_1d.csv", start="2016-06-01") for s in symbols}


def yearly(eq: pd.Series) -> pd.Series:
    y = eq.resample("YE").last()
    prev = pd.concat([pd.Series([eq.iloc[0]], index=[eq.index[0]]), y.iloc[:-1]])
    return pd.Series((y.values / prev.values - 1) * 100, index=y.index.year).round(1)


def report(name, res):
    m = res.metrics()
    print(f"{name:38s} CAGR {m['cagr_%']:6.1f}%  DD {m['max_dd_%']:6.1f}%  Sharpe {m['sharpe']:5.2f}  "
          f"PF {m['profit_factor']:5.2f}  trades {m['trades']:4d}")
    return yearly(res.equity).rename(name)


def variants(data_core, data_all, base: Params):
    return {
        "A: 3 монети, 1 період": (data_core, [Sleeve(s, base) for s in CORE]),
        "B: 8 монет, 1 період": (data_all, [Sleeve(s, base) for s in ALL]),
        "C: 3 монети, ансамбль 20/30/55": (data_core, sum([ensemble(s, base) for s in CORE], [])),
        "D: 8 монет, ансамбль 20/30/55": (data_all, sum([ensemble(s, base) for s in ALL], [])),
    }


def main(start="2018-01-01"):
    dc, da = load(CORE), load(ALL)
    years = []
    for name, (d, sl) in variants(dc, da, BASE).items():
        years.append(report(name, run_multi(d, sl, start=start)))
    print("\nДохід по роках, %:")
    print(pd.concat(years, axis=1).to_string())


if __name__ == "__main__":
    main()
