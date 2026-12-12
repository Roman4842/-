"""Чи незалежні фільтри «зона обсягу» і «новини»? Угоди volume 2023–26, 11 монет:
4 групи (зона: стара/порожнеча) × (новини: за/проти), дні без новин — окремо. python research_news_zone.py"""
import json
import numpy as np
import pandas as pd
import intraday as it
from grow_max import SPECS

SEL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
S = pd.Series({pd.Timestamp(x["date"]): x["normalized"] for x in json.load(open("data/eodhd/btc_sent.json"))["BTC-USD.CC"]})
rows = []
for s in SPECS:
    df = it.load_h(s)
    sig = it.strat_breakout(df, n=96, max_bars=120, vol_mult=3.0, min_body=2.05, min_brk=1.02)
    _, t = it.backtest(df, sig, start="2023-01-01", be_r=1.0)
    t = t.drop_duplicates("entry").set_index("entry")
    a = it.atr(df).to_numpy(); h, l, c, v = (df[k].to_numpy() for k in ("high", "low", "close", "volume"))
    for i, sg in sig.items():
        if i < 720 or i + 1 >= len(df) or df.index[i + 1] not in t.index:
            continue
        lo, hi = l[i - 720:i].min(), h[i - 720:i].max()
        idx = np.clip(((c[i - 720:i] - lo) / (hi - lo) * 48).astype(int), 0, 47)
        vol = np.bincount(idx, weights=v[i - 720:i], minlength=48)
        mid = lo + (np.arange(48) + 0.5) * (hi - lo) / 48
        a0, a1 = sorted((c[i], c[i] + sg.side * 4 * a[i]))
        snt = S.get(df.index[i].normalize() - pd.Timedelta(days=1))
        rows.append(dict(t=df.index[i], R=t.loc[df.index[i + 1], "R"], grp="SEL" if s in SEL else "HOLD",
                         zone="стара" if vol[(mid >= a0) & (mid <= a1)].sum() > 0 else "порожн",
                         news="немає" if snt is None or pd.isna(snt) else "за" if sg.side * snt > 0 else "проти"))
X = pd.DataFrame(rows)
for name, p in {"SEL 23–24": X[(X.grp == "SEL") & (X.t < "2025")], "SEL 25–26": X[(X.grp == "SEL") & (X.t >= "2025")],
                "HOLD 23–24": X[(X.grp == "HOLD") & (X.t < "2025")], "HOLD 25–26": X[(X.grp == "HOLD") & (X.t >= "2025")]}.items():
    g = p.groupby(["zone", "news"]).R.agg(["count", "mean"])
    print(f"\n{name}:\n" + "\n".join(f"  зона {z:6s} новини {n:5s}: {int(r['count']):3d} угод, сер. R {r['mean']:+.2f}" for (z, n), r in g.iterrows()))
