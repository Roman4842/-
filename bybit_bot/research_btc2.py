"""BTC: «маніпуляції» як КОНТЕКСТ для об'ємного пробою (а не окрема стратегія). Для кожного пробою volume —
ознаки лише з минулого; середнє R на DEV 2023–24 і TEST 2025–26; BTC і ETH окремо (вибірки малі!).
 swept   — за 24 год до пробою був прокол протилежного краю каналу з поверненням (зняли стопи → пішли в бік)
 squeeze — канал вузький: (макс−мін за 96 год) / ATR < медіани
 session — година пробою: Азія 00–07, Європа 07–13, США 13–21, ніч 21–24 UTC
 weekend — субота/неділя
 vbig    — обсяг пробою ≥ 6× середнього (дуже великі гроші)
python research_btc2.py"""
import numpy as np
import pandas as pd
import intraday as it

rows = []
for s in ("BTCUSDT", "ETHUSDT"):
    df = it.load_h(s)
    sig = it.strat_breakout(df, n=96, max_bars=120, vol_mult=3.0, min_body=2.05, min_brk=1.02)
    _, t = it.backtest(df, sig, start="2023-01-01", be_r=1.0)
    t = t.drop_duplicates("entry").set_index("entry")
    a = it.atr(df).to_numpy(); h, l, c, v = (df[k].to_numpy() for k in ("high", "low", "close", "volume"))
    vavg = df.volume.rolling(96).mean().shift(1).to_numpy()
    for i, sg in sig.items():
        if i + 1 >= len(df) or df.index[i + 1] not in t.index:
            continue
        hi, lo = h[i - 96:i].max(), l[i - 96:i].min()
        sw = False
        for j in range(i - 24, i):                   # прокол протилежного краю каналу (на момент j) і повернення
            lo_j, hi_j = l[j - 96:j].min(), h[j - 96:j].max()
            if sg.side > 0 and l[j] < lo_j and c[j] > lo_j: sw = True
            if sg.side < 0 and h[j] > hi_j and c[j] < hi_j: sw = True
        hr = df.index[i].hour
        rows.append(dict(sym=s[:3], t=df.index[i], R=t.loc[df.index[i + 1], "R"], swept=sw,
                         width=(hi - lo) / a[i], session="Азія" if hr < 7 else "Європа" if hr < 13 else "США" if hr < 21 else "ніч",
                         weekend=df.index[i].weekday() >= 5, vbig=v[i] >= 6 * vavg[i]))
X = pd.DataFrame(rows)
X["squeeze"] = X.width < X[X.t < "2025"].width.median()
X["per"] = np.where(X.t < "2025", "DEV", "TEST")
for f in ("swept", "squeeze", "session", "weekend", "vbig"):
    g = X.groupby(["sym", "per", f]).R.agg(["count", "mean"]).round(2)
    print(f"\n{f}:\n" + "\n".join(f"  {s} {p:4s} {str(k):7s}: {int(r['count']):3d} угод, сер. {r['mean']:+.2f}R" for (s, p, k), r in g.iterrows()))
