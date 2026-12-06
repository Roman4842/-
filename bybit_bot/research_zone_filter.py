"""Зона накопичення ВСЕРЕДИНІ бота (не окремо): пробої volume (як у справжньому боті) + ознаки зони
з профілю обсягу як фільтр. Ознаки на свічці пробою (лише минуле):
  ahead  — частка обсягу 30-денного профілю в смузі [ціна, ціна ± 4 ATR] у бік угоди (мало = «тонко попереду»)
  bigpoc — (ціна − POC 30 днів) × напрям / ATR (>0 = біла лінія великої зони вже позаду)
  smallpoc — те саме для профілю 4 діб (зона перед пробоєм)
Поріг — на DEV 2023–24 (5 монет), перевірка TEST 2025–26 і 6 нових монет. python research_zone_filter.py"""
import numpy as np
import pandas as pd

import intraday as it
from grow_max import SPECS

SEL = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT"]
BINS = 48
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
        sd = sg.side
        feats = {}
        for name, N in (("big", 720), ("small", 96)):
            lo, hi = l[i - N:i].min(), h[i - N:i].max()
            idx = np.clip(((c[i - N:i] - lo) / (hi - lo) * BINS).astype(int), 0, BINS - 1)
            vol = np.bincount(idx, weights=v[i - N:i], minlength=BINS)
            poc = lo + (vol.argmax() + 0.5) * (hi - lo) / BINS
            feats[name + "poc"] = sd * (c[i] - poc) / a[i]
            if name == "big":
                edges = lo + np.arange(BINS + 1) * (hi - lo) / BINS
                a0, a1 = sorted((c[i], c[i] + sd * 4 * a[i]))
                mid = (edges[:-1] + edges[1:]) / 2
                feats["ahead"] = vol[(mid >= a0) & (mid <= a1)].sum() / vol.sum()
        rows.append(dict(sym=s, t=df.index[i], R=t.loc[df.index[i + 1], "R"], grp="SEL" if s in SEL else "HOLD", **feats))
X = pd.DataFrame(rows)
P = {"DEV": X[(X.grp == "SEL") & (X.t < "2025")], "TEST": X[(X.grp == "SEL") & (X.t >= "2025")],
     "HOLD 23–24": X[(X.grp == "HOLD") & (X.t < "2025")], "HOLD 25–26": X[(X.grp == "HOLD") & (X.t >= "2025")]}
print("кореляція з R:", {f: " ".join(f"{p.R.corr(p[f]):+.2f}" for p in P.values()) for f in ("ahead", "bigpoc", "smallpoc")})
print("\nфільтр (поріг і напрям — найкращі на DEV, залишає ≥ 40% угод); сума R без → з фільтром:")
dev = P["DEV"]
for f in ("ahead", "bigpoc", "smallpoc"):
    best = None
    for q in (0.4, 0.5, 0.6):
        for side in ("<=", ">="):
            thr = dev[f].quantile(q if side == "<=" else 1 - q)
            keep = dev[dev[f] <= thr] if side == "<=" else dev[dev[f] >= thr]
            if len(keep) >= 0.4 * len(dev) and (best is None or keep.R.sum() > best[0]):
                best = (keep.R.sum(), side, thr)
    _, side, thr = best
    out = []
    for name, p in P.items():
        k = p[p[f] <= thr] if side == "<=" else p[p[f] >= thr]
        out.append(f"{name} {p.R.sum():+6.1f}→{k.R.sum():+6.1f} ({len(k)}/{len(p)})")
    print(f"  {f:8s} {side}{thr:+.3g}: " + "  ".join(out))

print("\nпробій УСЕРЕДИНІ 30-денної зони (попереду є обсяг) vs у ПОРОЖНЕЧУ (ahead = 0): угод / середнє R / сума R")
for name, p in P.items():
    a_, b_ = p[p.ahead > 0], p[p.ahead == 0]
    print(f"  {name:11s} всередині: {len(a_):3d} / {a_.R.mean():+.2f} / {a_.R.sum():+6.1f}   порожнеча: {len(b_):3d} / {b_.R.mean():+.2f} / {b_.R.sum():+6.1f}")
