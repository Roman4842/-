"""Відомі безкоштовні індикатори (як на TradingView) у вигляді «голосів» −1/0/+1 за напрямок,
і складений індикатор SunBlock Consensus: зважена сума голосів, ваги — з минулого (walk-forward).
Усі голоси рахуються лише по закритих свічках (без заглядання вперед)."""
import numpy as np
import pandas as pd


def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rma(s, n): return s.ewm(alpha=1 / n, adjust=False).mean()
def sma(s, n): return s.rolling(n).mean()


def _atr(df, n=14):
    pc = df.close.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def wma(s, n):
    w = np.arange(1, n + 1)
    return s.rolling(n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


def supertrend(df, n=10, k=3.0):
    a = _atr(df, n).to_numpy(); h, l, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    mid = (h + l) / 2; ub0, lb0 = mid + k * a, mid - k * a
    ub, lb, d = ub0.copy(), lb0.copy(), np.ones(len(c))
    for i in range(1, len(c)):
        ub[i] = ub0[i] if (ub0[i] < ub[i - 1] or c[i - 1] > ub[i - 1]) else ub[i - 1]
        lb[i] = lb0[i] if (lb0[i] > lb[i - 1] or c[i - 1] < lb[i - 1]) else lb[i - 1]
        d[i] = 1 if c[i] > ub[i - 1] else -1 if c[i] < lb[i - 1] else d[i - 1]
    return pd.Series(d, df.index)


def psar(df, step=0.02, mx=0.2):
    h, l = df.high.to_numpy(), df.low.to_numpy()
    d, ep, af, sar = 1, h[0], step, l[0]
    out = np.ones(len(h))
    for i in range(1, len(h)):
        sar = sar + af * (ep - sar)
        if d > 0:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar: d, sar, ep, af = -1, ep, l[i], step
            elif h[i] > ep: ep, af = h[i], min(af + step, mx)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar: d, sar, ep, af = 1, ep, h[i], step
            elif l[i] < ep: ep, af = l[i], min(af + step, mx)
        out[i] = d
    return pd.Series(out, df.index)


def votes(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = df.close, df.high, df.low, df.volume
    V = {}
    sg = lambda x: np.sign(x).fillna(0)
    # --- тренд
    V["EMA 9/21"] = sg(ema(c, 9) - ema(c, 21))
    V["EMA 50/200"] = sg(ema(c, 50) - ema(c, 200))
    V["Ціна > EMA200"] = sg(c - ema(c, 200))
    V["Hull MA 55"] = sg(wma(2 * wma(c, 27) - wma(c, 55), 7).diff())
    m = ema(c, 12) - ema(c, 26); V["MACD"] = sg(m - ema(m, 9))
    V["Supertrend 10/3"] = supertrend(df)
    V["Parabolic SAR"] = psar(df)
    tk, kj = (h.rolling(9).max() + l.rolling(9).min()) / 2, (h.rolling(26).max() + l.rolling(26).min()) / 2
    sa, sb = ((tk + kj) / 2).shift(26), ((h.rolling(52).max() + l.rolling(52).min()) / 2).shift(26)
    V["Ichimoku хмара"] = np.where(c > np.maximum(sa, sb), 1, np.where(c < np.minimum(sa, sb), -1, 0))
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), df.index); mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), df.index)
    a14 = _atr(df, 14); pdi, mdi = 100 * rma(pdm, 14) / a14, 100 * rma(mdm, 14) / a14
    adx = rma(100 * (pdi - mdi).abs() / (pdi + mdi), 14)
    V["ADX/DMI"] = np.where(adx > 20, np.sign(pdi - mdi), 0)
    ar_up = h.rolling(26).apply(np.argmax, raw=True) / 25; ar_dn = l.rolling(26).apply(np.argmin, raw=True) / 25
    V["Aroon"] = sg(ar_up - ar_dn)
    V["Donchian 20"] = np.where(c >= h.rolling(20).max(), 1, np.where(c <= l.rolling(20).min(), -1, 0))
    kc_m = ema(c, 20); V["Keltner"] = np.where(c > kc_m + 2 * _atr(df, 10), 1, np.where(c < kc_m - 2 * _atr(df, 10), -1, 0))
    # --- осцилятори (класично: вихід із зони = сигнал за напрямком моментуму)
    d = c.diff(); rsi = 100 - 100 / (1 + rma(d.clip(lower=0), 14) / rma(-d.clip(upper=0), 14))
    V["RSI 14 > 50"] = sg(rsi - 50)
    V["RSI перекупл./перепрод."] = np.where(rsi > 70, -1, np.where(rsi < 30, 1, 0))
    k = 100 * (c - l.rolling(14).min()) / (h.rolling(14).max() - l.rolling(14).min()); dd = sma(k, 3)
    V["Stochastic"] = np.where((k > dd) & (dd < 20), 1, np.where((k < dd) & (dd > 80), -1, 0))
    tp = (h + l + c) / 3; cci = (tp - sma(tp, 20)) / (0.015 * tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True))
    V["CCI 20"] = np.where(cci > 100, 1, np.where(cci < -100, -1, 0))
    V["Williams %R"] = np.where(-100 * (h.rolling(14).max() - c) / (h.rolling(14).max() - l.rolling(14).min()) > -20, 1,
                                np.where(-100 * (h.rolling(14).max() - c) / (h.rolling(14).max() - l.rolling(14).min()) < -80, -1, 0))
    V["Momentum 10"] = sg(c - c.shift(10))
    bbm, bbs = sma(c, 20), c.rolling(20).std()
    V["Bollinger"] = np.where(c > bbm + 2 * bbs, 1, np.where(c < bbm - 2 * bbs, -1, 0))
    sq_on = (bbm + 2 * bbs < kc_m + 1.5 * _atr(df, 20)) & (bbm - 2 * bbs > kc_m - 1.5 * _atr(df, 20))
    mom = c - ((h.rolling(20).max() + l.rolling(20).min()) / 2 + sma(c, 20)) / 2
    V["Squeeze Momentum"] = np.where(~sq_on, np.sign(mom), 0)
    # --- обсяг
    obv = (np.sign(d).fillna(0) * v).cumsum(); V["OBV"] = sg(obv - ema(obv, 20))
    mfm = ((c - l) - (h - c)) / (h - l).replace(0, np.nan); V["CMF 20"] = sg((mfm * v).rolling(20).sum() / v.rolling(20).sum())
    rmf = tp * v; pos = rmf.where(tp.diff() > 0, 0).rolling(14).sum(); neg = rmf.where(tp.diff() < 0, 0).rolling(14).sum()
    mfi = 100 - 100 / (1 + pos / neg); V["MFI"] = np.where(mfi > 80, -1, np.where(mfi < 20, 1, 0))
    day = df.index.normalize(); vw = (tp * v).groupby(day).cumsum() / v.groupby(day).cumsum()
    V["VWAP"] = sg(c - vw)
    out = pd.DataFrame({k: pd.Series(np.asarray(x, float), df.index) for k, x in V.items()}).fillna(0)
    return out
