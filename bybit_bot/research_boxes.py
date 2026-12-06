"""«Сходинки» зі скриншоту користувача: боковик-прямокутник (усі закриття за length свічок у межах
середнє ± mult×ATR, як Range Detector на TradingView) з профілем обсягу; пробій прямокутника за трендом EMA
→ вхід, стоп — POC або середина прямокутника, ціль — висота прямокутника від пробою (measured move) або 3R.
30m і 1h, 11 монет; найкращий на DEV і навчання 6 міс. python research_boxes.py"""
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import intraday as it
from grow_max import SPECS
from indicators import ema
from research_golden import load, poc_level
from research_setups import report

COINS = list(SPECS)


def boxes(df, length, mult, stop_kind, tgt, vol_mult, emas=(50, 200)):
    a = it.atr(df).to_numpy(); o, h, l, c, v = (df[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    tr = np.sign(ema(df.close, emas[0]) - ema(df.close, emas[1])).to_numpy()
    va = df.volume.rolling(length).mean().shift(1).to_numpy()
    out = {}
    start = None                                       # початок поточного прямокутника
    for i in range(max(length, emas[1]) + 1, len(df)):
        if start is None:
            w = c[i - length:i]
            if np.all(np.abs(w - w.mean()) <= mult * a[i - 1]):
                start = i - length                     # знайшли боковик
            continue
        seg = slice(start, i)
        top, bot = h[seg].max(), l[seg].min()
        mid = c[start:i].mean()
        if abs(c[i] - mid) <= mult * a[i] and l[i] >= bot - mult * a[i] and h[i] <= top + mult * a[i]:
            continue                                   # прямокутник триває
        sd = 1 if c[i] > top else -1 if c[i] < bot else 0
        if sd and tr[i] == sd and (not vol_mult or v[i] > vol_mult * va[i]):
            p = poc_level(h[seg], l[seg], c[seg], v[seg])
            stop = (p if stop_kind == "poc" else mid) - sd * 0.1 * a[i]
            risk = abs(c[i] - stop)
            if risk > 0.2 * a[i] and sd * (c[i] - stop) > 0:
                target = c[i] + sd * (top - bot) if tgt == "mm" else c[i] + sd * tgt * risk
                out[i] = it.Sig(sd, np.nan, stop, target, 1, 4 * length)
        start = None                                   # прямокутник закінчився
    return out


GRID = list(itertools.product((20, 40), (0.5, 1.0), ("poc", "mid"), ("mm", 3.0), (0.0, 2.0)))


def run(args):
    tf, sym, g = args
    df = load(sym, tf)
    _, t = it.backtest(df, boxes(df, *g), start="2023-01-01", bar_hours=0.5 if tf == "30m" else 1.0)
    t["sym"], t["g"] = sym, [g] * len(t)
    return t


if __name__ == "__main__":
    print("=== прямокутники-сходинки: найкращий на DEV (2023–24, 5 монет) і навчання 6 міс; сума R за 2025–26 ===")
    for tf in ("30m", "1h"):
        with ProcessPoolExecutor(4) as pool:
            T = pd.concat(pool.map(run, [(tf, s, g) for s in COINS for g in GRID]), ignore_index=True)
        T.to_pickle(f"/tmp/claude-0/s/789596385157/scratchpad/boxes_{tf}.pkl")
        report(T, f"{tf} пробій прямокутника")
        T["entry"] = pd.to_datetime(T.entry)
        s = T.groupby("g").R.agg(["sum", "count", "mean"]).sort_values("sum", ascending=False)
        print(f"    усі монети 2023–26: варіантів у плюсі {(s['sum'] > 0).sum()}/{len(s)}; топ-3:")
        print(s.head(3).round(2).to_string().replace("\n", "\n      "))
