"""SunBlock Consensus: 24 індикатори TradingView голосують; ваги — з минулих 6 місяців (walk-forward).
Перевірка: (1) сила кожного індикатора, (2) окрема стратегія, (3) фільтр для пробоїв volume.
DEV 2023–24 (вибір), TEST 2025–26 (перевірка). python research_consensus.py"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import indicators as ind
import intraday as it

MAIN = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
ALTS = ["XRPUSDT", "DOGEUSDT", "LINKUSDT", "ADAUSDT", "AVAXUSDT"]
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
H = {"1h": 24, "4h": 6}            # горизонт прогнозу: 1 доба


def load(sym, tf):
    df = it.load_h(sym)
    return df if tf == "1h" else df.resample(tf).agg(AGG).dropna()


def weights_wf(V, fwd, look_m=6):
    """Щомісяця: вага = середнє(голос × майбутня дохідність) за останні look_m місяців, лише вже відомі."""
    W = pd.DataFrame(np.nan, index=V.index, columns=V.columns)
    ic = V.mul(fwd, axis=0)
    months = V.index.to_period("M").unique()
    for m in months:
        t0 = m.start_time
        past = ic[(ic.index < t0 - pd.Timedelta(days=2)) & (ic.index >= t0 - pd.DateOffset(months=look_m))]
        if len(past) < 200:
            continue
        w = past.mean() / past.std()
        W.loc[(W.index >= t0) & (W.index < (m + 1).start_time)] = w.values
    return W


def prep(args):
    sym, tf = args
    df = load(sym, tf)
    V = ind.votes(df)
    fwd = np.log(df.close.shift(-H[tf]) / df.close)
    W = weights_wf(V, fwd)
    score_w = (V * W).sum(axis=1) / W.abs().sum(axis=1)
    score_eq = V.mean(axis=1)
    return sym, tf, df, V, fwd, score_w, score_eq


def strat(df, score, thr, tf):
    a = it.atr(df).to_numpy(); s = score.to_numpy(); c = df.close.to_numpy()
    out = {}
    for i in range(1, len(df)):
        for sd in (1, -1):
            if sd * s[i] > thr and not sd * s[i - 1] > thr:
                out[i] = it.Sig(sd, np.nan, c[i] - sd * 2 * a[i], np.nan, 1, H[tf] * 5)
    return out


def period(t, a, b):
    return t[(t.entry >= a) & (t.entry < b)].R


if __name__ == "__main__":
    jobs = [(s, tf) for s in MAIN + ALTS for tf in ("1h", "4h")]
    with ProcessPoolExecutor() as pool:
        P = list(pool.map(prep, jobs))
    # (1) сила кожного індикатора: середнє голос×доходність за добу, у б.п., DEV і TEST
    rows = []
    for sym, tf, df, V, fwd, *_ in P:
        for per, a, b in (("DEV", "2023", "2025"), ("TEST", "2025", "2027")):
            m = (V.index >= a) & (V.index < b)
            rows.append(pd.Series(V[m].mul(fwd[m], axis=0).mean() * 1e4, name=(tf, per, sym)))
    E = pd.DataFrame(rows)
    print("=== (1) середній виграш голосу за добу, б.п. (усі монети): DEV → TEST ===")
    for tf in ("1h", "4h"):
        d = E.xs(tf, level=0).groupby(level=0).mean().T
        d["стабільний"] = np.sign(d.DEV) == np.sign(d.TEST)
        print(f"\n-- {tf} --"); print(d.sort_values("DEV", ascending=False).round(1).to_string())
    # (2) окрема стратегія: вхід при перетині порогу, стоп 2 ATR, трейл 3 ATR, макс 5 діб
    print("\n=== (2) стратегія Consensus (сума R; DEV 2023–24 / TEST 2025–26) ===")
    for kind in ("eq", "w"):
        for tf in ("1h", "4h"):
            for thr in (0.3, 0.5, 0.7):
                for grp, syms in (("BTC+ETH+SOL", MAIN), ("альти", ALTS)):
                    dv, ts, n = 0, 0, 0
                    for sym, tf2, df, V, fwd, sw, se in P:
                        if tf2 != tf or sym not in syms:
                            continue
                        sc = se if kind == "eq" else sw.fillna(0)
                        _, t = it.backtest(df, strat(df, sc, thr, tf), start="2023-03-01", trail_k=3.0,
                                           bar_hours=1 if tf == "1h" else 4)
                        dv += period(t, "2023", "2025").sum(); ts += period(t, "2025", "2027").sum(); n += len(t)
                    print(f"  {'рівні ваги' if kind == 'eq' else 'ваги з минулого'} {tf} поріг {thr}: {grp:12s} "
                          f"DEV {dv:+7.1f}R  TEST {ts:+7.1f}R  угод {n}")
    # (3) фільтр для пробоїв volume (годинні): брати лише коли Consensus згоден з напрямком
    print("\n=== (3) фільтр для пробоїв volume (з фільтром імпульсу, беззбиток 1R) ===")
    for kind in ("eq", "w"):
        for thr in (0.0, 0.2, 0.4):
            res = {}
            for grp, syms in (("BTC+ETH+SOL", MAIN), ("альти", ALTS)):
                base = [0, 0]; flt = [0, 0]
                for sym, tf2, df, V, fwd, sw, se in P:
                    if tf2 != "1h" or sym not in syms:
                        continue
                    sc = (se if kind == "eq" else sw.fillna(0)).to_numpy()
                    sig = it.strat_breakout(df, n=96, max_bars=120, vol_mult=3.0, min_body=2.05, min_brk=1.02)
                    sig_f = {i: s for i, s in sig.items() if s.side * sc[i] > thr}
                    for tgt, sg in ((base, sig), (flt, sig_f)):
                        _, t = it.backtest(df, sg, start="2023-03-01", be_r=1.0)
                        tgt[0] += period(t, "2023", "2025").sum(); tgt[1] += period(t, "2025", "2027").sum()
                res[grp] = (base, flt)
            print(f"  {'рівні' if kind == 'eq' else 'з минулого'} поріг {thr}: " + "   ".join(
                f"{g}: DEV {b[0]:+.1f}→{f[0]:+.1f}R, TEST {b[1]:+.1f}→{f[1]:+.1f}R" for g, (b, f) in res.items()))
