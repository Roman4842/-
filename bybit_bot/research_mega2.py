"""Перебір ТИСЯЧ сигналів: pandas-ta (154 індикатори × довжини 7/14/30/60/120) + TA-Lib (250 функцій,
включно зі свічковими патернами, × періоди). Кожен вихід → голос; «за» і «проти» — 2 сигнали.
Відбір ЛИШЕ на DEV (2023–24, 5 монет), перевірка TEST (2025–26) і HOLD (6 монет, не бачені).
python research_mega2.py"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import intraday as it
from research_consensus import AGG
from research_mega import SEL, HOLD, SKIP, R

warnings.filterwarnings("ignore")
LENS = (7, 14, 30, 60, 120)


def vote(x: pd.Series, discrete=False):
    if discrete:
        return np.sign(x).astype("int8")
    z = (x - x.rolling(100).mean()) / x.rolling(100).std()
    return np.sign(z).fillna(0).astype("int8")


def features(sym):
    import pandas_ta as pta
    import talib
    from talib import abstract
    df = it.load_h(sym).resample("4h").agg(AGG).dropna()
    cols = {}

    def add(key, x, discrete=False):
        x = pd.to_numeric(pd.Series(np.asarray(x, float), df.index), errors="coerce")
        if x.notna().mean() < 0.8 or x.nunique() < (2 if discrete else 5):
            return
        cols[key] = vote(x, discrete)
    for name in sorted(n for n in dir(df.ta) if not n.startswith("_") and n not in SKIP):
        seen = set()
        for L in (None,) + LENS:
            try:
                r = getattr(df.copy().ta, name)() if L is None else getattr(df.copy().ta, name)(length=L)
            except Exception:
                continue
            if r is None:
                continue
            r = r.to_frame() if isinstance(r, pd.Series) else r
            sig = tuple(r.columns)
            if sig in seen:
                continue
            seen.add(sig)
            for c in r.columns:
                add(f"pta:{name}:{c}", r[c])
    inp = {"open": df.open.values.copy(), "high": df.high.values, "low": df.low.values, "close": df.close.values,
           "volume": df.volume.values.astype(float)}
    for fn in talib.get_functions():
        if fn in ("MAVP",):
            continue
        f = abstract.Function(fn)
        grp = f.info["group"]
        variants = [None]
        if "timeperiod" in f.parameters:
            variants += list(LENS)
        for L in variants:
            try:
                out = f(inp) if L is None else f(inp, timeperiod=L)
            except Exception:
                continue
            outs = out if isinstance(out, list) else [out]
            for j, o in enumerate(outs):
                add(f"talib:{fn}:{L or 'def'}:{j}", o, discrete=(grp == "Pattern Recognition"))
    F = pd.DataFrame(cols, index=df.index)
    F = F.T.drop_duplicates().T.astype("int8")
    fwd = np.log(df.close.shift(-6) / df.close)
    return sym, df, F, fwd


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        P = {s: (df, F, fwd) for s, df, F, fwd in pool.map(features, SEL + HOLD)}
    common = sorted(set.intersection(*[set(P[s][1].columns) for s in P]))
    print(f"виходів індикаторів: {len(common)}  →  сигналів (за/проти): {len(common) * 2}")
    dev = []
    for s in SEL:
        df, F, fwd = P[s]
        m = (F.index >= "2023-03-01") & (F.index < "2025-01-01")
        dev.append(F.loc[m, common].astype(float).mul(fwd[m], axis=0))
    D = pd.concat(dev).dropna()
    t = D.mean() / D.std() * np.sqrt(len(D) / 6)
    t = t.fillna(0)
    sign = np.sign(t)
    rank = t.abs().sort_values(ascending=False)
    print(f"сигналів із |t| > 3 на DEV: {(rank > 3).sum()} (випадково очікується ~{len(rank) * 2 * 0.0027:.0f})")
    print("Топ-15 на DEV:")
    for k in rank.index[:15]:
        print(f"  {k:45s} {t[k]:+.2f}")
    Fall = pd.concat([P[s][1].loc[(P[s][1].index >= "2023-03-01") & (P[s][1].index < "2025-01-01"), common] for s in SEL]).astype(float)
    chosen = []
    for k in rank.index:
        a = Fall[k] * sign[k]
        if all(abs(np.corrcoef(a, Fall[c] * sign[c])[0, 1]) < 0.7 for c in chosen):
            chosen.append(k)
        if len(chosen) >= 80:
            break
    print("\n=== Свій індикатор із K найкращих (відбір на DEV); сума R ===")
    import indicators as ind
    for K in (10, 20, 40, 80):
        sel = chosen[:K]
        for thr in (0.5, 0.6, 0.7):
            res = {"DEV 5 монет": 0, "TEST 5 монет": 0, "HOLD 2023–24": 0, "HOLD 2025–26": 0}
            for s in SEL + HOLD:
                df, F, fwd = P[s]
                sc = (F[sel].astype(float) * sign[sel]).mean(axis=1)
                if s in SEL:
                    res["DEV 5 монет"] += R(df, sc, thr, "2023", "2025"); res["TEST 5 монет"] += R(df, sc, thr, "2025", "2027")
                else:
                    res["HOLD 2023–24"] += R(df, sc, thr, "2023", "2025"); res["HOLD 2025–26"] += R(df, sc, thr, "2025", "2027")
            print(f"  K={K:2d} поріг {thr}: " + "  ".join(f"{k} {v:+6.1f}" for k, v in res.items()))
    pd.Series(chosen).to_csv("/tmp/claude-0/s/789596385157/scratchpad/mega2_chosen.csv")
    pd.Series(t).to_csv("/tmp/claude-0/s/789596385157/scratchpad/mega2_t.csv")
