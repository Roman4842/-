"""Правило користувача: зона накоплення з профілем обсягу; біла лінія = POC. Ціна трохи пробиває POC →
одразу вхід у бік пробою. Тонкі смужки профілю (мало обсягу) з боку пробою = ціна піде туди легко.
Параметри: зона N свічок, частка обсягу профілю за POC у бік пробою ≤ thin (1.0 = без фільтра),
ширина зони ≤ W ATR, стоп k ATR за POC, ціль — край зони або 2R. 30m і 1h. python research_poc_cross.py"""
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import intraday as it
from grow_max import SPECS
from research_golden import load
from research_setups import report

COINS = list(SPECS)
BINS = 24


def poc_cross(df, N, thin, W, k, tgt):
    a = it.atr(df).to_numpy(); h, l, c, v = (df[x].to_numpy() for x in ("high", "low", "close", "volume"))
    out = {}
    for i in range(N + 2, len(df)):
        lo, hi = l[i - N:i].min(), h[i - N:i].max()
        if hi <= lo or (hi - lo) > W * a[i]:
            continue
        idx = np.clip(((c[i - N:i] - lo) / (hi - lo) * BINS).astype(int), 0, BINS - 1)
        vol = np.bincount(idx, weights=v[i - N:i], minlength=BINS)
        kp = vol.argmax(); p = lo + (kp + 0.5) * (hi - lo) / BINS
        if c[i - 1] >= p and c[i] < p - 0.1 * a[i]:
            sd = -1; beyond = vol[:kp].sum() / vol.sum()
        elif c[i - 1] <= p and c[i] > p + 0.1 * a[i]:
            sd = 1; beyond = vol[kp + 1:].sum() / vol.sum()
        else:
            continue
        if beyond > thin:                 # з боку пробою занадто «товсто» — пропускаємо
            continue
        stop = p - sd * k * a[i]
        edge = lo if sd < 0 else hi
        target = edge if tgt == "edge" else c[i] + sd * tgt * abs(c[i] - stop)
        if sd * (target - c[i]) <= 0.3 * abs(c[i] - stop):
            continue
        out[i] = it.Sig(sd, np.nan, stop, target, 1, N)
    return out


GRID = list(itertools.product((24, 48, 96), (0.25, 0.4, 1.0), (8.0, 1e9), (0.5, 1.0), ("edge", 2.0)))


def run(args):
    tf, sym, g = args
    df = load(sym, tf)
    _, t = it.backtest(df, poc_cross(df, *g), start="2023-01-01", bar_hours=0.5 if tf == "30m" else 1.0)
    t["sym"], t["g"] = sym, [g] * len(t)
    return t


if __name__ == "__main__":
    print("=== пробій POC зони накопичення (правило користувача); сума R за 2025–26 ===")
    for tf in ("30m", "1h"):
        with ProcessPoolExecutor(4) as pool:
            T = pd.concat(pool.map(run, [(tf, s, g) for s in COINS for g in GRID]), ignore_index=True)
        report(T, f"{tf} пробій POC")
        T["entry"] = pd.to_datetime(T.entry)
        s = T.groupby("g").R.agg(["sum", "count", "mean"]).sort_values("mean", ascending=False)
        eth = T[T.sym == "ETHUSDT"].groupby("g").R.sum()
        print(f"    усі 11 монет 2023–26: у плюсі {(s['sum'] > 0).sum()}/{len(s)}; ETH окремо у плюсі {(eth > 0).sum()}/{len(eth)}")
        print(f"    найкраща середня угода: {s['mean'].iloc[0]:+.3f}R ({int(s['count'].iloc[0])} угод), параметри {s.index[0]}")
