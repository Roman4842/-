"""Ковзний walk-forward: щороку обираємо параметри лише на минулих даних
(усі монети разом) і торгуємо ними наступний рік. Порівнюємо з фіксованими.

python walkforward.py
"""
from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from backtest import Result, load_csv, run_backtest
from strategy import Params

SYMS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT"]
GRID = [dict(entry_len=e, exit_len=x, trend_len=t, stop_atr=s, risk_per_trade=0.02)
        for e, x, t, s in itertools.product([20, 30, 55], [10, 20], [50, 100, 200], [2.0, 3.0, 4.0]) if x < e]
FIXED = dict(entry_len=30, exit_len=20, trend_len=50, stop_atr=3.0, risk_per_trade=0.02)
DATA = {s: load_csv(f"data/{s}_1d.csv", start="2016-06-01") for s in SYMS}


def daily_returns(kw: dict) -> pd.DataFrame:
    """Денні доходи кожної монети для одного набору параметрів (вся історія)."""
    cols = {}
    for s, df in DATA.items():
        r = run_backtest(df, Params(**kw))
        cols[s] = r.equity.pct_change()
    return pd.DataFrame(cols)


def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std() * np.sqrt(365)) if len(r) > 30 and r.std() > 0 else -9.0


def main():
    with ProcessPoolExecutor() as ex:
        rets = list(ex.map(daily_returns, GRID))
    fixed = daily_returns(FIXED)
    # портфель = рівна вага монет, що існують на дату
    port = [r.mean(axis=1, skipna=True) for r in rets]
    port_fixed = fixed.mean(axis=1, skipna=True)

    wf_parts, chosen = [], []
    for year in range(2020, 2027):
        train = slice("2018-01-01", f"{year - 1}-12-31")
        scores = [sharpe(p[train]) for p in port]
        best = int(np.argmax(scores))
        chosen.append((year, GRID[best], round(scores[best], 2)))
        wf_parts.append(port[best][str(year)])
    wf = pd.concat(wf_parts)

    def stats(r):
        eq = (1 + r.fillna(0)).cumprod()
        m = Result(eq, []).metrics()
        return f"CAGR {m['cagr_%']:5.1f}%  DD {m['max_dd_%']:6.1f}%  Sharpe {m['sharpe']:.2f}"

    print("Обрані щороку параметри (лише на минулих даних):")
    for y, kw, sc in chosen:
        print(f"  {y}: entry={kw['entry_len']} exit={kw['exit_len']} trend={kw['trend_len']} "
              f"stop={kw['stop_atr']}  (train Sharpe {sc})")
    print("\n2020–2026:")
    print("  Ковзний walk-forward :", stats(wf))
    print("  Фіксовані 30/20/50/3 :", stats(port_fixed["2020":]))
    allsh = sorted(sharpe(p["2020":]) for p in port)
    print(f"  Уся сітка (Sharpe): мін {allsh[0]:.2f}, медіана {np.median(allsh):.2f}, макс {allsh[-1]:.2f}")


if __name__ == "__main__":
    main()
