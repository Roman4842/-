"""Сетапи зі скриншоту користувача (TradingView, Flux Charts):
1) Fibonacci Golden Wave (20, 0.5, 0.618): «золота кишеня» — відкат у зону 50–61.8% останнього імпульсу
   за N свічок, за трендом EMA → лімітка на 0.5, стоп за 0.786 (або за початком імпульсу), ціль — екстремум або 2R.
2) Профіль обсягу: POC (рівень з найбільшим обсягом) за N свічок; відкат до POC за трендом → лімітка на POC.
Таймфрейми 30m і 1h, 11 монет, комісії Bybit; найкращий на DEV і «навчання» 6 міс. python research_golden.py"""
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import intraday as it
from grow_max import SPECS
from indicators import ema
from research_setups import report

COINS = list(SPECS)
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def load(sym, tf):
    return it.load_h(sym) if tf == "1h" else it.load_15(sym).resample("30min").agg(AGG).dropna()


def golden(df, N, emas, stopf, tgt, wait):
    a = it.atr(df).to_numpy(); c, h, l = df.close.to_numpy(), df.high.to_numpy(), df.low.to_numpy()
    tr = np.sign(ema(df.close, emas[0]) - ema(df.close, emas[1])).to_numpy()
    H = df.high.rolling(N).max().to_numpy(); L = df.low.rolling(N).min().to_numpy()
    out = {}
    for i in range(max(N, emas[1]) + 1, len(df)):
        rng = H[i] - L[i]
        if rng < 2 * a[i]:
            continue
        if tr[i] > 0 and h[i] == H[i]:                  # новий максимум імпульсу вгору
            sd, ext, base = 1, H[i], L[i]
        elif tr[i] < 0 and l[i] == L[i]:                # новий мінімум імпульсу вниз
            sd, ext, base = -1, L[i], H[i]
        else:
            continue
        entry = ext - sd * 0.5 * rng
        stop = ext - sd * stopf * rng - sd * 0.1 * a[i]
        target = ext if tgt == "ext" else entry + sd * tgt * abs(entry - stop)
        out[i] = it.Sig(sd, entry, stop, target, wait, 4 * N)
    return out


def poc_level(h, l, c, v, bins=24):
    lo, hi = l.min(), h.max()
    if hi <= lo:
        return np.nan
    idx = np.clip(((c - lo) / (hi - lo) * bins).astype(int), 0, bins - 1)
    vol = np.bincount(idx, weights=v, minlength=bins)
    k = vol.argmax()
    return lo + (k + 0.5) * (hi - lo) / bins


def poc(df, N, emas, wait, rr, k):
    a = it.atr(df).to_numpy(); c, h, l, v = (df[x].to_numpy() for x in ("close", "high", "low", "volume"))
    tr = np.sign(ema(df.close, emas[0]) - ema(df.close, emas[1])).to_numpy()
    out = {}
    for i in range(max(N, emas[1]) + 1, len(df), max(1, N // 8)):   # переоцінка профілю кожні N/8 свічок
        p = poc_level(h[i - N + 1:i + 1], l[i - N + 1:i + 1], c[i - N + 1:i + 1], v[i - N + 1:i + 1])
        if np.isnan(p) or tr[i] == 0:
            continue
        sd = int(tr[i])
        if sd * (c[i] - p) < 0.5 * a[i]:                # ціна має бути з боку тренду від POC
            continue
        stop = p - sd * k * a[i]
        out[i] = it.Sig(sd, p, stop, p + sd * rr * k * a[i], wait, N)
    return out


SETUPS = {
    "Golden Wave (Fib 0.5–0.618)": (golden, list(itertools.product((20, 50), ((9, 21), (50, 200)), (0.786, 1.0), ("ext", 2.0), (10, 30)))),
    "відкат до POC профілю обсягу": (poc, list(itertools.product((48, 96, 192), ((9, 21), (50, 200)), (6, 24), (2.0, 3.0), (1.0, 1.5)))),
}


def run(args):
    name, tf, sym, g = args
    df = load(sym, tf)
    _, t = it.backtest(df, SETUPS[name][0](df, *g), start="2023-01-01", bar_hours=0.5 if tf == "30m" else 1.0)
    t["sym"], t["g"] = sym, [g] * len(t)
    return t


if __name__ == "__main__":
    print("=== найкращий на DEV (2023–24, 5 монет) і навчання 6 міс; сума R за 2025–26 ===")
    for tf in ("30m", "1h"):
        for name, (_, grid) in SETUPS.items():
            with ProcessPoolExecutor(4) as pool:
                T = pd.concat(pool.map(run, [(name, tf, s, g) for s in COINS for g in grid]), ignore_index=True)
            report(T, f"{tf} {name}")
