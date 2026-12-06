"""Два види накоплення зі скриншоту: велика зона (широкий прямокутник, профіль за Nb свічок) і мала
(вузька, за Ns свічок) — «практично однакові». Сигнал: пробій POC малої зони, коли ціна вже по той самий бік
POC великої зони (обидві згодні) + фільтр тонкого боку. 30m і 1h. python research_poc_two.py"""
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


def prof(h, l, c, v):
    lo, hi = l.min(), h.max()
    if hi <= lo:
        return lo, hi, lo, np.ones(BINS), 0
    idx = np.clip(((c - lo) / (hi - lo) * BINS).astype(int), 0, BINS - 1)
    vol = np.bincount(idx, weights=v, minlength=BINS); kp = vol.argmax()
    return lo, hi, lo + (kp + 0.5) * (hi - lo) / BINS, vol, kp


def two_zones(df, Ns, Nb, thin, k, tgt):
    a = it.atr(df).to_numpy(); h, l, c, v = (df[x].to_numpy() for x in ("high", "low", "close", "volume"))
    out = {}
    for i in range(Nb + 2, len(df)):
        lo, hi, p, vol, kp = prof(h[i - Ns:i], l[i - Ns:i], c[i - Ns:i], v[i - Ns:i])
        if hi <= lo:
            continue
        if c[i - 1] >= p and c[i] < p - 0.1 * a[i]:
            sd = -1; beyond = vol[:kp].sum() / vol.sum()
        elif c[i - 1] <= p and c[i] > p + 0.1 * a[i]:
            sd = 1; beyond = vol[kp + 1:].sum() / vol.sum()
        else:
            continue
        if beyond > thin:
            continue
        blo, bhi, bp, _, _ = prof(h[i - Nb:i], l[i - Nb:i], c[i - Nb:i], v[i - Nb:i])
        if sd * (c[i] - bp) <= 0:              # велика зона не згодна
            continue
        stop = p - sd * k * a[i]
        edge = blo if sd < 0 else bhi
        target = edge if tgt == "edge" else c[i] + sd * tgt * abs(c[i] - stop)
        if sd * (target - c[i]) <= 0.3 * abs(c[i] - stop):
            continue
        out[i] = it.Sig(sd, np.nan, stop, target, 1, Nb)
    return out


GRID = list(itertools.product((24, 48), (96, 192), (0.25, 0.4, 1.0), (0.5, 1.0), ("edge", 2.0)))


def run(args):
    tf, sym, g = args
    df = load(sym, tf)
    _, t = it.backtest(df, two_zones(df, *g), start="2023-01-01", bar_hours=0.5 if tf == "30m" else 1.0)
    t["sym"], t["g"] = sym, [g] * len(t)
    return t


if __name__ == "__main__":
    print("=== два види зон: мала + велика згодні; сума R за 2025–26 ===")
    for tf in ("30m", "1h"):
        with ProcessPoolExecutor(4) as pool:
            T = pd.concat(pool.map(run, [(tf, s, g) for s in COINS for g in GRID]), ignore_index=True)
        report(T, f"{tf} дві зони")
        s = T.groupby("g").R.agg(["sum", "count", "mean"]).sort_values("mean", ascending=False)
        eth = T[T.sym == "ETHUSDT"].groupby("g").R.sum()
        print(f"    усі 11 монет 2023–26: у плюсі {(s['sum'] > 0).sum()}/{len(s)}; ETH у плюсі {(eth > 0).sum()}/{len(eth)}; "
              f"найкраща середня угода {s['mean'].iloc[0]:+.3f}R ({int(s['count'].iloc[0])} угод) {s.index[0]}")
