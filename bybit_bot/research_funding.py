"""Чи допомагає ставка фінансування (позиціонування натовпу) фільтрувати пробої режиму volume?
Дані: Kraken Futures, погодинно, 2025-12 → 2026-12 (data/funding). Поріг вибираємо на 1-й половині, перевіряємо на 2-й.
python research_funding.py"""
import json

import numpy as np
import pandas as pd

import intraday as it

KR = {"BTCUSDT": "XBT", "ETHUSDT": "ETH", "SOLUSDT": "SOL", "XRPUSDT": "XRP", "DOGEUSDT": "DOGE", "LINKUSDT": "LINK"}
SPLIT = pd.Timestamp("2026-06-01")


def funding(sym):
    r = json.load(open(f"data/funding/PF_{KR[sym]}USD.json"))["rates"]
    s = pd.Series([x["relativeFundingRate"] for x in r], index=pd.to_datetime([x["timestamp"] for x in r], utc=True).tz_localize(None))
    return s


rows = []
for sym in KR:
    df = it.load_h(sym)
    f = funding(sym)
    f24 = f.rolling(24).mean()                     # середня за добу
    z = (f24 - f24.rolling(24 * 30).mean()) / f24.rolling(24 * 30).std()   # незвичність відносно місяця
    for body, brk in ((0.0, 0.0), (2.05, 1.02)):
        _, t = it.backtest(df, it.strat_breakout(df, n=96, max_bars=120, vol_mult=3.0, min_body=body, min_brk=brk),
                           start="2026-01-05", be_r=1.0)
        for _, tr in t.iterrows():
            e = tr.entry
            k = f24.index.searchsorted(e) - 1
            if k < 24 * 31:
                continue
            rows.append(dict(sym=sym, filt=body > 0, entry=e, side=tr.side, R=tr.R,
                             fs=tr.side * f24.iloc[k] * 1e6, zs=tr.side * z.iloc[k]))
T = pd.DataFrame(rows).dropna()
for filt in (False, True):
    d = T[T.filt == filt]
    a, b = d[d.entry < SPLIT], d[d.entry >= SPLIT]
    print(f"\n=== {'з фільтром імпульсу' if filt else 'без фільтра'}: угод {len(a)} (1-ша пол.) / {len(b)} (2-га) ===")
    print(f"  кореляція R з фінансуванням у бік угоди: 1-ша {a.R.corr(a.fs):+.2f}, 2-га {b.R.corr(b.fs):+.2f};"
          f"  з незвичністю (z): {a.R.corr(a.zs):+.2f}, {b.R.corr(b.zs):+.2f}")
    for col in ("fs", "zs"):
        best = None
        for q in (0.5, 0.6, 0.7, 0.8, 0.9):
            thr = a[col].quantile(q)
            keep = a[a[col] <= thr]
            if best is None or keep.R.sum() > best[1]:
                best = (thr, keep.R.sum(), q)
        thr = best[0]
        kb = b[b[col] <= thr]
        print(f"  пропускати угоди з {col} > {thr:.3g} (вибрано на 1-й, квантиль {best[2]}): "
              f"1-ша {a.R.sum():+.1f}R → {best[1]:+.1f}R;  2-га {b.R.sum():+.1f}R → {kb.R.sum():+.1f}R "
              f"(угод {len(b)}→{len(kb)})")
