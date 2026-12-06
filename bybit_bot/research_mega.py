"""«Перебрати всі індикатори і зібрати свій»: ~150 індикаторів pandas-ta (ті самі, що в TradingView),
кожен вихід → 2 сигнали (за трендом / проти). Відбір найкращих ЛИШЕ на DEV (2023–24, 5 монет),
перевірка на TEST (2025–26) і на монетах HOLD, яких відбір не бачив. python research_mega.py"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import indicators as ind
import intraday as it
from research_consensus import AGG

warnings.filterwarnings("ignore")
SEL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]          # на них відбираємо
HOLD = ["LINKUSDT", "ADAUSDT", "AVAXUSDT", "LTCUSDT", "DOTUSDT", "BCHUSDT"]  # не бачили
SKIP = {"cdl_pattern", "cdl_z", "td_seq", "tos_stdevall", "ichimoku", "dpo", "ha", "vp", "long_run", "short_run",
        "tsignals", "xsignals", "above", "below", "above_value", "below_value", "cross", "cross_value", "decreasing",
        "increasing", "log_return", "percent_return", "drawdown", "categories", "adjusted", "datetime_ordered",
        "reverse", "to_utc", "version", "ticker", "study", "help", "constants", "cores", "exchange", "last_run",
        "mp", "custom", "time_range", "cdl", "pdist", "entropy"}


def features(sym):
    import pandas_ta as ta
    df = it.load_h(sym).resample("4h").agg(AGG).dropna()
    cols = {}
    for name in sorted(n for n in dir(df.ta) if not n.startswith("_") and n not in SKIP):
        try:
            r = getattr(df.copy().ta, name)()
        except Exception:
            continue
        if r is None:
            continue
        r = r.to_frame() if isinstance(r, pd.Series) else r
        for c in r.columns:
            x = pd.to_numeric(r[c], errors="coerce").reindex(df.index)
            if x.notna().mean() < 0.8 or x.nunique() < 5:
                continue
            # без заглядання: pandas-ta рахує по минулому; dpo/ichimoku зі зсувом уперед — пропущені
            z = (x - x.rolling(100).mean()) / x.rolling(100).std()
            cols[f"{name}:{c}"] = np.sign(z).fillna(0)
    F = pd.DataFrame(cols, index=df.index)
    fwd = np.log(df.close.shift(-6) / df.close)      # дохідність за наступну добу
    return sym, df, F, fwd


def strat(df, sc, thr):
    a = it.atr(df).to_numpy(); s = sc.to_numpy(); c = df.close.to_numpy(); out = {}
    for i in range(1, len(df)):
        for sd in (1, -1):
            if sd * s[i] > thr and not sd * s[i - 1] > thr:
                out[i] = it.Sig(sd, np.nan, c[i] - sd * 2 * a[i], np.nan, 1, 30)
    return out


def R(df, sc, thr, a, b):
    t = it.backtest(df, strat(df, sc, thr), start="2023-03-01", trail_k=3.0, bar_hours=4)[1]
    return t[(t.entry >= a) & (t.entry < b)].R.sum()


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        P = {s: (df, F, fwd) for s, df, F, fwd in pool.map(features, SEL + HOLD)}
    common = sorted(set.intersection(*[set(P[s][1].columns) for s in P]))
    print(f"індикаторних виходів: {len(common)}  →  сигналів (×2 напрямки): {len(common) * 2}")
    # оцінка кожного сигналу на DEV: t-статистика голос×доходність, об'єднано по 5 монетах
    dev = []
    for s in SEL:
        df, F, fwd = P[s]
        m = (F.index >= "2023-03-01") & (F.index < "2025-01-01")
        dev.append(F.loc[m, common].mul(fwd[m], axis=0))
    D = pd.concat(dev).dropna()
    t = D.mean() / D.std() * np.sqrt(len(D) / 6)          # /6: перекриття добових горизонтів
    sign = np.sign(t)                                     # мінус = сигнал працює «проти»
    rank = t.abs().sort_values(ascending=False)
    print("\nТоп-15 на DEV (t-стат.; − означає «навпаки»):")
    for k in rank.index[:15]:
        print(f"  {k:40s} {t[k]:+.2f}")
    # прибрати дублікати: жадібно, кореляція голосів < 0.7
    Fall = pd.concat([P[s][1].loc[(P[s][1].index >= "2023-03-01") & (P[s][1].index < "2025-01-01"), common] for s in SEL])
    chosen = []
    for k in rank.index:
        if all(abs(np.corrcoef(Fall[k] * sign[k], Fall[c] * sign[c])[0, 1]) < 0.7 for c in chosen):
            chosen.append(k)
        if len(chosen) >= 40:
            break
    print(f"\n=== Свій індикатор із K найкращих (відбір на DEV) vs Consensus-24; сума R, вхід при перетині порогу ===")
    rows = []
    for K in (5, 10, 20, 40):
        sel = chosen[:K]
        for thr in (0.5, 0.6, 0.7):
            res = {"DEV 5 монет": 0, "TEST 5 монет": 0, "HOLD 2023–24": 0, "HOLD 2025–26": 0}
            for s in SEL + HOLD:
                df, F, fwd = P[s]
                sc = (F[sel] * sign[sel]).mean(axis=1)
                if s in SEL:
                    res["DEV 5 монет"] += R(df, sc, thr, "2023", "2025"); res["TEST 5 монет"] += R(df, sc, thr, "2025", "2027")
                else:
                    res["HOLD 2023–24"] += R(df, sc, thr, "2023", "2025"); res["HOLD 2025–26"] += R(df, sc, thr, "2025", "2027")
            print(f"  K={K:2d} поріг {thr}: " + "  ".join(f"{k} {v:+6.1f}" for k, v in res.items()))
    for thr in (0.6, 0.7):
        res = {"DEV 5 монет": 0, "TEST 5 монет": 0, "HOLD 2023–24": 0, "HOLD 2025–26": 0}
        for s in SEL + HOLD:
            df = P[s][0]; sc = ind.votes(df).mean(axis=1)
            if s in SEL:
                res["DEV 5 монет"] += R(df, sc, thr, "2023", "2025"); res["TEST 5 монет"] += R(df, sc, thr, "2025", "2027")
            else:
                res["HOLD 2023–24"] += R(df, sc, thr, "2023", "2025"); res["HOLD 2025–26"] += R(df, sc, thr, "2025", "2027")
        print(f"  Consensus-24 поріг {thr}: " + "  ".join(f"{k} {v:+6.1f}" for k, v in res.items()))
    pd.Series(chosen).to_csv("/tmp/claude-0/s/789596385157/scratchpad/mega_chosen.csv")
