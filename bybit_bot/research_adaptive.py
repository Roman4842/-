"""«Навчання» бота: щомісяця вибирати найкращі налаштування з сітки (81 варіант) за останні L місяців
і торгувати ними наступний місяць. Вибір — ЛИШЕ з минулих даних (walk-forward).
Порівняння з фіксованими налаштуваннями. Одиниці — R (ризик угоди). python research_adaptive.py"""
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import intraday as it

MAIN = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
OTHER = ["XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "BCHUSDT"]
GRID = list(itertools.product((72, 96, 120), (2.5, 3.0, 4.0), (0.0, 1.39, 2.05), (0.0, 0.53, 1.02)))
FIXED = (96, 3.0, 2.05, 1.02)
BASE = (96, 3.0, 0.0, 0.0)


def trades_for(args):
    sym, g = args
    n, vm, body, brk = g
    df = it.load_h(sym)
    _, t = it.backtest(df, it.strat_breakout(df, n=n, max_bars=120, vol_mult=vm, min_body=body, min_brk=brk),
                       start="2023-01-01", be_r=1.0)
    t["sym"], t["g"] = sym, [g] * len(t)
    return t


def walk(T: pd.DataFrame, syms, look: int, score: str):
    T = T[T.sym.isin(syms)].copy()
    T["m"] = T.entry.dt.to_period("M")
    months = pd.period_range("2024-01", "2026-12", freq="M")
    out, chosen = [], []
    for m in months:
        hist = T[(T.m < m) & (T.m >= m - look)]
        if score == "fixed":
            g = FIXED
        elif score == "base":
            g = BASE
        else:
            st = hist.groupby("g").R.agg(["mean", "count", "std"])
            st = st[st["count"] >= 10]
            if st.empty:
                g = FIXED
            elif score == "tstat":
                g = (st["mean"] / st["std"] * np.sqrt(st["count"])).idxmax()
            else:   # "sum": найбільша сума R
                g = (st["mean"] * st["count"]).idxmax()
        chosen.append(g)
        out.append(T[(T.m == m) & (T.g.apply(lambda x: x == g))].R.sum())
    r = pd.Series(out, index=months)
    return r, chosen


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        T = pd.concat(pool.map(trades_for, [(s, g) for s in MAIN + OTHER for g in GRID]), ignore_index=True)
    T.to_pickle("/tmp/claude-0/s/789596385157/scratchpad/grid_trades.pkl")
    for label, syms in (("BTC+ETH+SOL", MAIN), ("8 інших монет", OTHER)):
        print(f"\n=== {label}: щомісячний вибір налаштувань, 2024-01 → 2026-12 (сума R; Sharpe місяців) ===")
        rows = [("фіксовані: без фільтра", "base", 0), ("фіксовані: з фільтром імпульсу", "fixed", 0)]
        rows += [(f"навчання: {s}, вікно {l} міс", s, l) for s in ("tstat", "sum") for l in (3, 6, 12)]
        for name, sc, l in rows:
            r, ch = walk(T, syms, l, sc)
            sh = r.mean() / r.std() * np.sqrt(12) if r.std() > 0 else 0
            r25 = r[r.index >= pd.Period("2025-01", "M")]
            print(f"  {name:36s} усього {r.sum():+7.1f}R  (2025–26: {r25.sum():+6.1f}R)  Sharpe {sh:5.2f}  "
                  f"мінусових місяців {(r < 0).mean()*100:3.0f}%  різних налаштувань {len(set(ch))}")
