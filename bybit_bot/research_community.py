"""22 популярні відкриті скрипти TradingView (community.py): кожен окремо, разом, і разом із Consensus-24.
Відбору немає (рівні ваги) — тому TEST/HOLD чесні. python research_community.py"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import community as cm
import indicators as ind
import intraday as it
from research_consensus import AGG
from research_mega import R

SEL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
HOLD = ["LINKUSDT", "ADAUSDT", "AVAXUSDT", "LTCUSDT", "DOTUSDT", "BCHUSDT"]


def prep(s):
    df = it.load_h(s).resample("4h").agg(AGG).dropna()
    return s, df, cm.votes(df), ind.votes(df), np.log(df.close.shift(-6) / df.close)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        P = {s: r for s, *r in pool.map(prep, SEL + HOLD)}
    print("=== кожен скрипт: виграш голосу за добу, б.п. (усі 11 монет) ===")
    rows = {}
    for per, a, b in (("2023–24", "2023-03", "2025"), ("2025–26", "2025", "2027")):
        X = pd.concat([P[s][1][(P[s][1].index >= a) & (P[s][1].index < b)].mul(P[s][3], axis=0) for s in P])
        rows[per] = X.mean() * 1e4
    T = pd.DataFrame(rows); T["стабільно"] = np.sign(T["2023–24"]) == np.sign(T["2025–26"])
    print(T.sort_values("2023–24", ascending=False).round(1).to_string())
    print("\n=== стратегія (вхід при перетині порогу, стоп 2 ATR, трейл 3 ATR, 4h), сума R ===")
    kinds = {"Community-22": lambda s: P[s][1].mean(axis=1), "Consensus-24": lambda s: P[s][2].mean(axis=1),
             "Разом-46": lambda s: pd.concat([P[s][1], P[s][2]], axis=1).mean(axis=1)}
    for name, f in kinds.items():
        for thr in (0.5, 0.6, 0.7):
            res = {"5 монет 23–24": 0, "5 монет 25–26": 0, "6 монет 23–24": 0, "6 монет 25–26": 0}
            for s in SEL + HOLD:
                df = P[s][0]; sc = f(s); g = "5" if s in SEL else "6"
                res[f"{g} монет 23–24"] += R(df, sc, thr, "2023", "2025"); res[f"{g} монет 25–26"] += R(df, sc, thr, "2025", "2027")
            print(f"  {name:13s} поріг {thr}: " + "  ".join(f"{k} {v:+6.1f}" for k, v in res.items()))
