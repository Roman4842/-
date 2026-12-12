"""Ручні сетапи трейдерів, кожен із сіткою параметрів і «навчанням» (щомісяця найкращий за 6 міс, лише минуле):
пробій-ретест рівня, ордер-блок (ретест останньої протилежної свічки перед імпульсом), подвійне дно/вершина,
пробій inside bar, поглинання на межі діапазону. 1h, 11 монет. python research_setups.py"""
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import intraday as it
from grow_max import SPECS

COINS = list(SPECS)
SEL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
NAN = np.nan


def _base(df):
    a = it.atr(df).to_numpy(); tr = it.daily_trend(df).to_numpy()
    return a, tr, *(df[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))


def retest(df, N, wait, rr, trend):
    """Пробій N-годинного рівня, потім повернення до нього (ретест) за ≤ wait год → вхід лімітом на рівні."""
    a, tr, o, h, l, c, v = _base(df)
    hh = df.high.rolling(N).max().shift(1).to_numpy(); ll = df.low.rolling(N).min().shift(1).to_numpy()
    out = {}
    for i in range(N + 1, len(df)):
        for sd, lvl in ((1, hh[i]), (-1, ll[i])):
            if trend and tr[i] * sd <= 0:
                continue
            if sd * (c[i] - lvl) > 0.5 * a[i]:
                st = lvl - sd * 1.5 * a[i]
                out[i] = it.Sig(sd, lvl, st, lvl + sd * rr * 1.5 * a[i], wait, 72)
    return out


def order_block(df, imp, wait, rr, trend):
    """Імпульсна свічка (тіло ≥ imp ATR) → остання протилежна свічка перед нею = ордер-блок;
    лімітка на верх/низ блоку, стоп за блоком."""
    a, tr, o, h, l, c, v = _base(df)
    out = {}
    for i in range(3, len(df)):
        body = c[i] - o[i]
        if abs(body) < imp * a[i]:
            continue
        sd = 1 if body > 0 else -1
        if trend and tr[i] * sd <= 0:
            continue
        j = i - 1
        if np.sign(c[j] - o[j]) != -sd:
            continue
        entry = h[j] if sd > 0 else l[j]; stop = (l[j] - 0.2 * a[i]) if sd > 0 else (h[j] + 0.2 * a[i])
        if sd * (entry - stop) <= 0:
            continue
        out[i] = it.Sig(sd, entry, stop, entry + sd * rr * abs(entry - stop), wait, 72)
    return out


def double_bottom(df, N, tol, rr, trend):
    """Два мінімуми в межах tol ATR за N год (другий — на поточній свічці) і закриття вище → лонг; дзеркально."""
    a, tr, o, h, l, c, v = _base(df)
    lmin = df.low.rolling(N).min().shift(6).to_numpy(); hmax = df.high.rolling(N).max().shift(6).to_numpy()
    out = {}
    for i in range(N + 7, len(df)):
        for sd in (1, -1):
            if trend and tr[i] * sd <= 0:
                continue
            ext, prev = (l[i], lmin[i]) if sd > 0 else (h[i], hmax[i])
            if abs(ext - prev) <= tol * a[i] and sd * (c[i] - o[i]) > 0 and sd * (c[i] - ext) > 0.5 * a[i]:
                st = ext - sd * 0.3 * a[i]
                out[i] = it.Sig(sd, NAN, st, c[i] + sd * rr * abs(c[i] - st), 1, 72)
    return out


def inside_bar(df, k, rr, trend, _x=0):
    """Свічка всередині попередньої → стоп-ордер на пробій її межі (через ціль/стоп як для ринкового входу)."""
    a, tr, o, h, l, c, v = _base(df)
    out = {}
    for i in range(2, len(df) - 1):
        if not (h[i] < h[i - 1] and l[i] > l[i - 1]) or (h[i] - l[i]) > k * a[i]:
            continue
        for sd in (1, -1):
            if trend and tr[i] * sd <= 0:
                continue
            if sd * (c[i] - (h[i] + l[i]) / 2) > 0:     # закриття в бік пробою
                st = l[i] if sd > 0 else h[i]
                out[i] = it.Sig(sd, NAN, st - sd * 0.1 * a[i], c[i] + sd * rr * abs(c[i] - st), 1, 48)
    return out


def engulf(df, N, rr, trend, _x=0):
    """Поглинання біля межі N-годинного діапазону (в нижній/верхній 20%) → розворот до іншої межі."""
    a, tr, o, h, l, c, v = _base(df)
    hh = df.high.rolling(N).max().to_numpy(); ll = df.low.rolling(N).min().to_numpy()
    out = {}
    for i in range(N + 1, len(df)):
        rng = hh[i] - ll[i]
        for sd in (1, -1):
            if trend and tr[i] * sd <= 0:
                continue
            near = (c[i] - ll[i] < 0.2 * rng) if sd > 0 else (hh[i] - c[i] < 0.2 * rng)
            eng = sd * (c[i] - o[i]) > 0 and sd * (o[i - 1] - c[i - 1]) > 0 and \
                (c[i] >= o[i - 1] and o[i] <= c[i - 1] if sd > 0 else c[i] <= o[i - 1] and o[i] >= c[i - 1])
            if near and eng:
                st = (min(l[i], l[i - 1]) if sd > 0 else max(h[i], h[i - 1])) - sd * 0.2 * a[i]
                out[i] = it.Sig(sd, NAN, st, c[i] + sd * rr * abs(c[i] - st), 1, N)
    return out


SETUPS = {
    "пробій-ретест": (retest, list(itertools.product((24, 48, 96), (6, 24), (1.5, 2.5, 4.0), (True, False)))),
    "ордер-блок": (order_block, list(itertools.product((1.5, 2.0, 3.0), (6, 24), (1.5, 2.5, 4.0), (True, False)))),
    "подвійне дно/вершина": (double_bottom, list(itertools.product((48, 96, 168), (0.3, 0.6), (1.5, 2.5, 4.0), (True, False)))),
    "inside bar": (inside_bar, list(itertools.product((0.8, 1.5), (1.5, 2.5, 4.0), (True, False)))),
    "поглинання на межі": (engulf, list(itertools.product((48, 96, 168), (1.5, 2.5, 4.0), (True, False)))),
}


def run(args):
    name, sym, g = args
    df = it.load_h(sym)
    _, t = it.backtest(df, SETUPS[name][0](df, *g), start="2023-01-01")
    t["sym"], t["g"], t["setup"] = sym, [g] * len(t), name
    return t


def report(T, name):
    T = T.copy(); T["entry"] = pd.to_datetime(T.entry); T["exit"] = pd.to_datetime(T.exit)
    T["m"] = T.entry.dt.to_period("M"); T["grp"] = np.where(T.sym.isin(SEL), "SEL", "HOLD")
    dev = T[(T.grp == "SEL") & (T.entry < "2025")]
    s = dev.groupby("g").R.sum().sort_values(ascending=False)
    best = s.index[0]
    line = [f"{name:22s} плюс на DEV {(s > 0).sum():2d}/{len(s):2d}"]
    for gname in ("SEL", "HOLD"):
        sub = T[T.grp == gname]
        fx = sub[sub.g.apply(lambda x: x == best)]
        f25 = fx[fx.entry >= "2025"].R.sum()
        res = 0.0
        for m in pd.period_range("2025-01", "2026-12", freq="M"):
            hist = sub[(sub.m < m) & (sub.m >= m - 6) & (sub.exit.dt.to_period("M") < m)]
            st = hist.groupby("g").R.agg(["sum", "count"]); st = st[st["count"] >= 10]
            if not st.empty:
                g = st["sum"].idxmax(); res += sub[(sub.m == m) & sub.g.apply(lambda x: x == g)].R.sum()
        line.append(f"{'5 монет' if gname == 'SEL' else '6 нових'} 2025–26: фікс. {f25:+6.1f}R, навчання {res:+6.1f}R")
    print("  " + " | ".join(line))


if __name__ == "__main__":
    print("=== ручні сетапи: найкращий на DEV (2023–24, 5 монет) і навчання 6 міс; сума R за 2025–26 ===")
    for name, (_, grid) in SETUPS.items():
        with ProcessPoolExecutor(4) as pool:
            T = pd.concat(pool.map(run, [(name, s, g) for s in COINS for g in grid]), ignore_index=True)
        report(T, name)
