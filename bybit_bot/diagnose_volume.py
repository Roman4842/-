"""Розбір поганих угод/місяців об'ємного пробою: що спільного у збиткових входах.
Шукаємо ЛИШЕ на DEV (BTC/ETH/SOL 2023–24); перевірка — TEST (2025–26) і HOLD (8 інших монет).
python diagnose_volume.py"""
import numpy as np
import pandas as pd

import intraday as it

MAIN = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
OTHER = ["XRPUSDT", "DOGEUSDT", "ADAUSDT", "LTCUSDT", "LINKUSDT", "AVAXUSDT", "DOTUSDT", "BCHUSDT"]


def features(df: pd.DataFrame) -> pd.DataFrame:
    """Ознаки на кожну годину (відомі на закритті свічки)."""
    a = it.atr(df)
    d = df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    da = it.atr(d, 14)
    dema = d.close.ewm(span=50, adjust=False).mean()
    # «сила тренду»: відстань денного закриття від EMA50 в денних ATR; ефективність руху за 20 днів
    eff = (d.close - d.close.shift(20)).abs() / d.close.diff().abs().rolling(20).sum()
    dfe = pd.DataFrame({"d_dist": ((d.close - dema) / da), "d_eff": eff, "d_atrpct": da / d.close,
                        "d_ret7": d.close.pct_change(7), "d_atr_ratio": da / da.rolling(60).median()}).shift(1)
    f = dfe.reindex(df.index, method="ffill")
    f["h_atrpct"] = a / df.close
    f["vol_ratio"] = df.volume / df.volume.rolling(96).mean().shift(1)
    f["hour"] = df.index.hour
    f["wday"] = df.index.weekday
    f["brk"] = (df.close - df.high.rolling(96).max().shift(1)) / a
    f["brk_dn"] = (df.low.rolling(96).min().shift(1) - df.close) / a
    f["body"] = (df.close - df.open).abs() / a
    return f


def trades(sym, a, b):
    df = it.load_h(sym)
    sig = it.strat_breakout(df, n=96, max_bars=120, vol_mult=3.0)
    _, t = it.backtest(df, sig, start=a, end=b, be_r=1.0)
    f = features(df)
    sig_t = df.index[df.index.get_indexer(t.entry) - 1]
    x = f.loc[sig_t].reset_index(drop=True)
    x["side"] = t.side.values
    x["brk_sz"] = np.where(x.side > 0, x.brk, x.brk_dn)
    x["d_dist_s"] = x.d_dist * x.side            # відстань від EMA у бік угоди
    x["d_ret7_s"] = x.d_ret7 * x.side
    x["R"] = t.R.values
    x["entry"] = t.entry.values
    x["sym"] = sym
    return x


def load(syms, a, b):
    return pd.concat([trades(s, a, b) for s in syms], ignore_index=True)


if __name__ == "__main__":
    dev = load(MAIN, "2023-01-01", "2025-01-01")
    print(f"DEV: угод {len(dev)}, середнє R {dev.R.mean():+.2f}, виграшних {(dev.R > 0).mean()*100:.0f}%")
    print("\nСереднє R по квартилях ознаки (DEV). Великий розрив між Q1 і Q4 = ознака щось розрізняє:")
    for col in ["d_dist_s", "d_eff", "d_atrpct", "d_atr_ratio", "d_ret7_s", "h_atrpct", "vol_ratio", "brk_sz", "body"]:
        q = pd.qcut(dev[col], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        g = dev.groupby(q, observed=True).R.agg(["mean", "count"])
        print(f"  {col:12s} " + "  ".join(f"{k}: {v['mean']:+.2f}R (n={int(v['count'])})" for k, v in g.iterrows()))
    h = dev.groupby(pd.cut(dev.hour, [0, 6, 12, 18, 24], right=False)).R.mean()
    print("  година UTC   " + "  ".join(f"{k}: {v:+.2f}R" for k, v in h.items()))
    w = dev.groupby(dev.wday).R.mean()
    print("  день тижня   " + "  ".join(f"{'ПнВтСрЧтПтСбНд'[2*k:2*k+2]}: {v:+.2f}R" for k, v in w.items()))
    # погані місяці
    m = dev.groupby(dev.entry.dt.to_period("M")).R.sum()
    print("\nНайгірші місяці DEV (сума R):", ", ".join(f"{k}: {v:+.1f}" for k, v in m.nsmallest(6).items()))
    print("Найкращі місяці DEV (сума R):", ", ".join(f"{k}: {v:+.1f}" for k, v in m.nlargest(6).items()))
    dev.to_pickle("/tmp/claude-0/s/789596385157/scratchpad/dev_trades.pkl")
