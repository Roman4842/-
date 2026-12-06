"""Настрій новин EODHD (BTC-USD.CC, демо-ключ) як фільтр пробоїв volume. Настрій ринку — для всіх монет.
Ознака лише з минулого: середній normalized за 1 і 7 попередніх днів, × напрям угоди (>0 = новини за угоду).
python research_sentiment.py"""
import json
import pandas as pd
import intraday as it
from grow_max import SPECS

SEL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
d = json.load(open("data/eodhd/btc_sent.json"))["BTC-USD.CC"]
S = pd.Series({pd.Timestamp(x["date"]): x["normalized"] for x in d}).sort_index()
S = S.asfreq("D")   # дні без новин = NaN (нейтрально)
s1 = S.shift(1); s7 = S.rolling(7).mean().shift(1)   # лише вчорашні та раніші дні
rows = []
for s in SPECS:
    df = it.load_h(s)
    sig = it.strat_breakout(df, n=96, max_bars=120, vol_mult=3.0, min_body=2.05, min_brk=1.02)
    _, t = it.backtest(df, sig, start="2023-01-01", be_r=1.0)
    t = t.drop_duplicates("entry").set_index("entry")
    for i, sg in sig.items():
        if i + 1 >= len(df) or df.index[i + 1] not in t.index:
            continue
        day = df.index[i].normalize()
        if day not in s1.index:
            continue
        rows.append(dict(sym=s, t=df.index[i], R=t.loc[df.index[i + 1], "R"], grp="SEL" if s in SEL else "HOLD",
                         f1=sg.side * s1[day], f7=sg.side * s7[day]))
X = pd.DataFrame(rows)
P = {"DEV 23–24": X[(X.grp == "SEL") & (X.t < "2025")], "TEST 25–26": X[(X.grp == "SEL") & (X.t >= "2025")],
     "HOLD 23–24": X[(X.grp == "HOLD") & (X.t < "2025")], "HOLD 25–26": X[(X.grp == "HOLD") & (X.t >= "2025")]}
for f in ("f1", "f7"):
    print(f"\n{f}: новини ЗА угоду (>0) / ПРОТИ (≤0) / немає даних: угод і середнє R")
    for n, p in P.items():
        a, b, z = p[p[f] > 0], p[p[f] <= 0], p[p[f].isna()]
        print(f"  {n:11s} за: {len(a):3d} {a.R.mean():+.2f}   проти: {len(b):3d} {b.R.mean():+.2f}   немає: {len(z):3d} {z.R.mean():+.2f}")
