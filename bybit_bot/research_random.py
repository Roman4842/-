"""Перевірка як у зовнішнього бектестера: стратегія volume (n=96, обсяг ×3, тіло 2.05, пробій 1.02, стоп 2 ATR,
беззбиток +1R, вихід 120 год) проти ВИПАДКОВИХ входів тієї ж кількості, у той самий бік за денним трендом,
з тими самими стопом і виходом. 2025–26 (нові дані). python research_random.py"""
import numpy as np
import pandas as pd
import intraday as it

rng = np.random.default_rng(0)
COINS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT"]
SIMS = 300
tot_s, tot_r = [], np.zeros(SIMS)
for s in COINS:
    df = it.load_h(s)
    sig = it.strat_breakout(df, n=96, max_bars=120, vol_mult=3.0, min_body=2.05, min_brk=1.02)
    _, t = it.backtest(df, sig, start="2025-01-01", be_r=1.0)
    R = t.R.to_numpy(); tot_s += list(R)
    a, tr = it.atr(df).to_numpy(), it.daily_trend(df).to_numpy(); c = df.close.to_numpy()
    cand = np.where((df.index >= "2025-01-01") & ~np.isnan(a) & (tr != 0))[0][:-130]
    rs = []
    for k in range(SIMS):
        pick = np.sort(rng.choice(cand, len(R), replace=False))
        rsig = {int(i): it.Sig(int(np.sign(tr[i])), np.nan, c[i] - np.sign(tr[i]) * 2 * a[i], np.nan, 1, 120) for i in pick}
        _, rt = it.backtest(df, rsig, start="2025-01-01", be_r=1.0)
        rs.append(rt.R.sum()); tot_r[k] += rt.R.sum()
    rs = np.array(rs)
    print(f"{s:9s} угод {len(R):3d}  стратегія сер. {R.mean():+.2f}R (сума {R.sum():+5.1f})   випадкові: медіана суми {np.median(rs):+5.1f}, "
          f"95% {np.percentile(rs, 95):+5.1f}, краще за стратегію {(rs >= R.sum()).mean()*100:.0f}% разів")
S = np.sum(tot_s)
print(f"\nРАЗОМ 6 монет: угод {len(tot_s)}, сер. {np.mean(tot_s):+.2f}R, сума {S:+.1f}R; випадкові медіана {np.median(tot_r):+.1f}, "
      f"95% {np.percentile(tot_r, 95):+.1f}, макс {tot_r.max():+.1f}; випадкові ≥ стратегії: {(tot_r >= S).mean()*100:.1f}%")
