"""Зона накоплення/розподілу (Вайкофф) перед пробоєм volume: чи кращі такі пробої?
Ознаки на свічці пробою (лише минуле): вузькість діапазону, тривалість боковика, обсяг на свічках
у бік пробою vs проти, OBV-дивергенція, «пружина» (spring/upthrust). Поріг — на DEV 2023–24
(BTC/ETH/SOL/XRP/DOGE), перевірка — TEST 2025–26 і монети HOLD. python research_accum.py"""
import numpy as np
import pandas as pd

import intraday as it
from grow_max import SPECS

SEL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
HOLD = [s for s in SPECS if s not in SEL]
N = 96

rows = []
for s in SEL + HOLD:
    df = it.load_h(s)
    sig = it.strat_breakout(df, n=N, max_bars=120, vol_mult=3.0, min_body=2.05, min_brk=1.02)
    _, t = it.backtest(df, sig, start="2023-01-01", be_r=1.0)
    t = t.set_index("entry")
    a = it.atr(df).to_numpy(); o, h, l, c, v = (df[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    obv = np.cumsum(np.sign(np.diff(c, prepend=c[0])) * v)
    for i, sg in sig.items():
        if i < 3 * N:
            continue
        e = df.index[i + 1] if i + 1 < len(df) else None
        if e is None or e not in t.index:
            continue
        R = t.loc[e, "R"]; R = R.iloc[0] if hasattr(R, "iloc") else R
        sd = sg.side
        w = slice(i - N, i)                                  # боковик ДО свічки пробою
        width = (h[w].max() - l[w].min()) / a[i]             # вузькість у ATR (менше = стиснення)
        prev_w = (h[i - 2 * N:i - N].max() - l[i - 2 * N:i - N].min()) / a[i]
        up = c[w] > o[w]
        vd = (v[w][up].sum() - v[w][~up].sum()) / v[w].sum() * sd   # обсяг у бік пробою
        obv_s = (obv[i - 1] - obv[i - N]) / v[w].sum() * sd
        px_s = (c[i - 1] - c[i - N]) / (a[i] * N ** 0.5) * sd
        div = obv_s - px_s * 0.1                              # OBV іде в бік пробою, ціна — ні
        lo_prev = l[i - N:i - 24].min() if sd > 0 else -h[i - N:i - 24].max()
        lo_last = l[i - 24:i].min() if sd > 0 else -h[i - 24:i].max()
        spring = float(lo_last < lo_prev)                     # прокол протилежної межі за останню добу
        rows.append(dict(sym=s, t=df.index[i], R=R, width=width, squeeze=width / prev_w, vd=vd, obv=obv_s, div=div,
                         spring=spring, grp="SEL" if s in SEL else "HOLD"))
X = pd.DataFrame(rows)
dev = X[(X.grp == "SEL") & (X.t < "2025")]
print(f"угод: DEV {len(dev)}, TEST {len(X[(X.grp=='SEL') & (X.t>='2025')])}, HOLD {len(X[X.grp=='HOLD'])}")
print("\nкореляція ознаки з R (DEV | TEST | HOLD 23–24 | HOLD 25–26):")
for f in ("width", "squeeze", "vd", "obv", "div", "spring"):
    parts = [dev, X[(X.grp == "SEL") & (X.t >= "2025")], X[(X.grp == "HOLD") & (X.t < "2025")], X[(X.grp == "HOLD") & (X.t >= "2025")]]
    print(f"  {f:8s} " + "  ".join(f"{p.R.corr(p[f]):+.2f}" for p in parts))
print("\nфільтр (поріг = квантиль на DEV, напрям — що краще на DEV); сума R  без → з фільтром:")
for f in ("width", "squeeze", "vd", "obv", "div", "spring"):
    best = None
    for q in (0.3, 0.5, 0.7):
        thr = dev[f].quantile(q)
        for side in ("<=", ">="):
            keep = dev[dev[f] <= thr] if side == "<=" else dev[dev[f] >= thr]
            if len(keep) >= 0.25 * len(dev) and (best is None or keep.R.sum() > best[0]):
                best = (keep.R.sum(), q, side, thr)
    _, q, side, thr = best
    out = []
    for name, p in (("DEV", dev), ("TEST", X[(X.grp == "SEL") & (X.t >= "2025")]),
                    ("HOLD 23–24", X[(X.grp == "HOLD") & (X.t < "2025")]), ("HOLD 25–26", X[(X.grp == "HOLD") & (X.t >= "2025")])):
        k = p[p[f] <= thr] if side == "<=" else p[p[f] >= thr]
        out.append(f"{name} {p.R.sum():+6.1f}→{k.R.sum():+6.1f} ({len(k)}/{len(p)})")
    print(f"  {f:7s} {side}{thr:.3g}: " + "  ".join(out))
