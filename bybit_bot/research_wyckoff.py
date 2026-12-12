"""Зона накоплення як ОКРЕМА стратегія (як торгують вручну): купівля в зоні, а не на пробої.
Боковик за N годин шириною ≤ W ATR; «пружина»: свічка проколює дно зони і закривається назад усередині
(за бажання — з обсягом > vm × середній) → лонг; стоп під пружиною; ціль — верх зони або 2R/3R.
Дзеркально для зони розподілу (upthrust → шорт). 162 варіанти; «навчання» — щомісяця вибір найкращого
за минулі 6 міс (лише минуле). Порівняння з фіксованим найкращим на DEV. python research_wyckoff.py"""
import itertools
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import intraday as it
from grow_max import SPECS

COINS = list(SPECS)
SEL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
GRID = list(itertools.product((48, 96, 168), (6.0, 10.0, 15.0), (0.0, 1.5, 3.0), ("top", 2.0, 3.0), (True, False)))


def strat_spring(df, N, W, vm, tgt, trend):
    a = it.atr(df).to_numpy(); tr = it.daily_trend(df).to_numpy()
    o, h, l, c, v = (df[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    hh = df.high.rolling(N).max().shift(1).to_numpy(); ll = df.low.rolling(N).min().shift(1).to_numpy()
    va = df.volume.rolling(N).mean().shift(1).to_numpy()
    out = {}
    for i in range(N + 2, len(df)):
        if not (hh[i] - ll[i]) <= W * a[i]:
            continue
        if vm and not v[i] > vm * va[i]:
            continue
        for sd in (1, -1):
            if trend and tr[i] * sd < 0:
                continue
            if sd > 0 and l[i] < ll[i] and c[i] > ll[i]:
                stop = l[i] - 0.2 * a[i]
            elif sd < 0 and h[i] > hh[i] and c[i] < hh[i]:
                stop = h[i] + 0.2 * a[i]
            else:
                continue
            risk = abs(c[i] - stop)
            if risk <= 0:
                continue
            target = (hh[i] if sd > 0 else ll[i]) if tgt == "top" else c[i] + sd * tgt * risk
            if sd * (target - c[i]) < 0.5 * risk:
                continue
            out[i] = it.Sig(sd, np.nan, stop, target, 1, N)
    return out


def run(args):
    sym, g = args
    df = it.load_h(sym)
    _, t = it.backtest(df, strat_spring(df, *g), start="2023-01-01")
    t["sym"], t["g"] = sym, [g] * len(t)
    return t


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        T = pd.concat(pool.map(run, [(s, g) for s in COINS for g in GRID]), ignore_index=True)
    T["entry"] = pd.to_datetime(T.entry); T["exit"] = pd.to_datetime(T.exit)
    T.to_pickle("/tmp/claude-0/s/789596385157/scratchpad/wyckoff_trades.pkl")
    T["m"] = T.entry.dt.to_period("M")
    T["grp"] = np.where(T.sym.isin(SEL), "SEL", "HOLD")
    dev = T[(T.grp == "SEL") & (T.entry < "2025")]
    s = dev.groupby("g").R.agg(["sum", "count", "mean"]).sort_values("sum", ascending=False)
    print(f"угод усього: {len(T)}; варіантів у плюсі на DEV: {(s['sum'] > 0).sum()} з {len(s)}")
    print("Топ-5 на DEV (N, ширина ATR, обсяг×, ціль, за трендом):")
    print(s.head(5).round(2).to_string())
    best = s.index[0]
    print("\n=== сума R по роках ===")
    for name, sub in (("SEL (5 монет)", T[T.grp == "SEL"]), ("HOLD (6 монет)", T[T.grp == "HOLD"])):
        fx = sub[sub.g.apply(lambda x: x == best)]
        print(f"  {name:15s} фіксований найкращий з DEV: " + "  ".join(
            f"{y}: {x:+6.1f}" for y, x in fx.groupby(fx.entry.dt.year).R.sum().items()))
        for L in (6, 12):
            res = []
            for m in pd.period_range("2024-01", "2026-12", freq="M"):
                hist = sub[(sub.m < m) & (sub.m >= m - L) & (sub.exit.dt.to_period("M") < m)]
                st = hist.groupby("g").R.agg(["sum", "count"]); st = st[st["count"] >= 10]
                if st.empty:
                    continue
                g = st["sum"].idxmax()
                res.append((m.year, sub[(sub.m == m) & sub.g.apply(lambda x: x == g)].R.sum()))
            r = pd.DataFrame(res, columns=["y", "R"]).groupby("y").R.sum()
            print(f"  {name:15s} навчання {L:2d} міс:            " + "  ".join(f"{y}: {x:+6.1f}" for y, x in r.items()))
