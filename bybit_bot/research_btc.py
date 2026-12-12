"""BTC: пошук слідів великих гравців і маніпуляцій. Кожна гіпотеза — кілька варіантів, вибір НАЙКРАЩОГО на
DEV 2023–24, перевірка на TEST 2025–26 (не підглядаючи) + ETH як контроль (без підбору). Вхід — ринком на
наступній свічці, стоп/ціль/час — у Sig. python research_btc.py
Гіпотези:
 SWEEP   — зняття стопів: хвіст за максимум/мінімум N годин з обсягом ≥ v×, закриття назад усередині → проти хвоста
 TRAP    — хибний пробій: об'ємний пробій каналу, але за k годин закриття знову в каналі → у протилежний бік
 ABSORB  — поглинання: обсяг ≥ v×, тіло ≤ 0.5 ATR, на краю діапазону N годин → розворот від краю
 CASCADE — каскад ліквідацій: діапазон свічки ≥ k ATR і обсяг ≥ v× → ставка на відкат (проти свічки)
 JUDAS   — сесійна маніпуляція: у 07–10 UTC прокол азійського діапазону (00–07 UTC) і повернення → проти проколу
 VOLBRK  — базова стратегія volume (для порівняння)"""
import itertools
import numpy as np
import pandas as pd
import intraday as it

NAN = float("nan")


def feats(df):
    a = it.atr(df).to_numpy(); tr = it.daily_trend(df).to_numpy()
    o, h, l, c, v = (df[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    vm = (df.volume / df.volume.rolling(96).mean().shift(1)).to_numpy()
    return a, tr, o, h, l, c, v, vm


def sweep(df, n=24, vmin=2.0, rr=2.0, trend=False):
    a, tr, o, h, l, c, v, vm = feats(df)
    hi = df.high.rolling(n).max().shift(1).to_numpy(); lo = df.low.rolling(n).min().shift(1).to_numpy()
    out = {}
    for i in range(100, len(df)):
        if vm[i] < vmin:
            continue
        if l[i] < lo[i] and c[i] > lo[i] and (not trend or tr[i] > 0):
            st = l[i] - 0.1 * a[i]; out[i] = it.Sig(1, NAN, st, c[i] + rr * (c[i] - st), 1, 48)
        elif h[i] > hi[i] and c[i] < hi[i] and (not trend or tr[i] < 0):
            st = h[i] + 0.1 * a[i]; out[i] = it.Sig(-1, NAN, st, c[i] - rr * (st - c[i]), 1, 48)
    return out


def trap(df, n=48, vmin=2.0, k=3, rr=2.0):
    a, tr, o, h, l, c, v, vm = feats(df)
    hi = df.high.rolling(n).max().shift(1).to_numpy(); lo = df.low.rolling(n).min().shift(1).to_numpy()
    out = {}
    for i in range(100, len(df) - k - 1):
        if vm[i] < vmin:
            continue
        j = i + k                                   # рішення лише на закритті свічки j (без підглядання)
        if c[i] > hi[i] and c[j] < hi[i]:
            st = max(h[i:j + 1]) + 0.1 * a[j]; out[j] = it.Sig(-1, NAN, st, c[j] - rr * (st - c[j]), 1, 48)
        elif c[i] < lo[i] and c[j] > lo[i]:
            st = min(l[i:j + 1]) - 0.1 * a[j]; out[j] = it.Sig(1, NAN, st, c[j] + rr * (c[j] - st), 1, 48)
    return out


def absorb(df, n=48, vmin=3.0, rr=2.0):
    a, tr, o, h, l, c, v, vm = feats(df)
    hi = df.high.rolling(n).max().shift(1).to_numpy(); lo = df.low.rolling(n).min().shift(1).to_numpy()
    out = {}
    for i in range(100, len(df)):
        if vm[i] < vmin or abs(c[i] - o[i]) > 0.5 * a[i]:
            continue
        if l[i] <= lo[i] + 0.25 * a[i]:
            st = l[i] - 0.5 * a[i]; out[i] = it.Sig(1, NAN, st, c[i] + rr * (c[i] - st), 1, 48)
        elif h[i] >= hi[i] - 0.25 * a[i]:
            st = h[i] + 0.5 * a[i]; out[i] = it.Sig(-1, NAN, st, c[i] - rr * (st - c[i]), 1, 48)
    return out


def cascade(df, k=3.0, vmin=4.0, rr=1.5):
    a, tr, o, h, l, c, v, vm = feats(df)
    out = {}
    for i in range(100, len(df)):
        if vm[i] < vmin or h[i] - l[i] < k * a[i]:
            continue
        sd = -1 if c[i] > o[i] else 1               # відкат проти свічки
        st = c[i] - sd * 1.5 * a[i]; out[i] = it.Sig(sd, NAN, st, c[i] + sd * rr * 1.5 * a[i], 1, 24)
    return out


def judas(df, rr=2.0, trend=False):
    a, tr, o, h, l, c, v, vm = feats(df)
    out = {}
    hrs = df.index.hour.to_numpy(); day = df.index.normalize()
    asia = df[(hrs >= 0) & (hrs < 7)].groupby(df[(hrs >= 0) & (hrs < 7)].index.normalize()).agg(hi=("high", "max"), lo=("low", "min"))
    ahi = day.map(asia.hi).to_numpy(dtype=float); alo = day.map(asia.lo).to_numpy(dtype=float)
    done = set()
    for i in range(100, len(df)):
        if not 7 <= hrs[i] <= 10 or day[i] in done or np.isnan(ahi[i]):
            continue
        if l[i] < alo[i] and c[i] > alo[i] and (not trend or tr[i] > 0):
            st = l[i] - 0.1 * a[i]; out[i] = it.Sig(1, NAN, st, c[i] + rr * (c[i] - st), 1, 24); done.add(day[i])
        elif h[i] > ahi[i] and c[i] < ahi[i] and (not trend or tr[i] < 0):
            st = h[i] + 0.1 * a[i]; out[i] = it.Sig(-1, NAN, st, c[i] - rr * (st - c[i]), 1, 24); done.add(day[i])
    return out


def volbrk(df, n=96, vmin=3.0):
    return it.strat_breakout(df, n=n, max_bars=120, vol_mult=vmin, min_body=2.05, min_brk=1.02)


GRID = {
    "SWEEP": (sweep, dict(n=[24, 48, 96], vmin=[1.5, 2.5, 4.0], rr=[1.5, 2.5], trend=[False, True]), {}),
    "TRAP": (trap, dict(n=[48, 96], vmin=[2.0, 3.0], k=[1, 3, 6], rr=[1.5, 2.5]), {}),
    "ABSORB": (absorb, dict(n=[24, 48, 96], vmin=[2.5, 4.0], rr=[1.5, 2.5]), {}),
    "CASCADE": (cascade, dict(k=[2.5, 3.5], vmin=[3.0, 5.0], rr=[1.0, 2.0]), {}),
    "JUDAS": (judas, dict(rr=[1.5, 2.5], trend=[False, True]), {}),
    "VOLBRK": (volbrk, dict(n=[96], vmin=[3.0]), {"be_r": 1.0}),
}


def run(df, fn, kw, bt, start, end):
    _, t = it.backtest(df, fn(df, **kw), start=start, end=end, **bt)
    return t.R.to_numpy() if len(t) else np.array([])


if __name__ == "__main__":
    btc, eth = it.load_h("BTCUSDT"), it.load_h("ETHUSDT")
    print(f"{'гіпотеза':8s} {'найкраще на DEV':42s} {'DEV 23–24':>17s} {'TEST 25–26':>17s} {'ETH TEST':>17s}")
    for name, (fn, grid, bt) in GRID.items():
        best = None
        for vals in itertools.product(*grid.values()):
            kw = dict(zip(grid, vals))
            R = run(btc, fn, kw, bt, "2023-01-01", "2025-01-01")
            if len(R) >= 20 and (best is None or R.mean() > best[0]):
                best = (R.mean(), kw, R)
        if best is None:
            print(f"{name:8s} замало угод"); continue
        _, kw, Rd = best
        Rt = run(btc, fn, kw, bt, "2025-01-01", None)
        Re = run(eth, fn, kw, bt, "2025-01-01", None)
        f = lambda R: f"{len(R):3d} / {R.mean():+.2f}R" if len(R) else "  0"
        print(f"{name:8s} {str(kw):42s} {f(Rd):>17s} {f(Rt):>17s} {f(Re):>17s}")
