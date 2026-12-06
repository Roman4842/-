"""Найпопулярніші ВІДКРИТІ скрипти спільноти TradingView, перенесені з Pine у Python (за формулами авторів).
Кожен дає голос −1/0/+1 лише з минулих свічок (версії, що перемальовують історію, зроблено причинними)."""
import numpy as np
import pandas as pd

from indicators import ema, rma, sma, wma, _atr


def _sg(x): return np.sign(x).fillna(0) if isinstance(x, pd.Series) else np.sign(np.nan_to_num(x))


def wavetrend(df, n1=10, n2=21):          # LazyBear WaveTrend (основа VuManChu Cipher B)
    ap = (df.high + df.low + df.close) / 3
    esa = ema(ap, n1); d = ema((ap - esa).abs(), n1)
    wt1 = ema((ap - esa) / (0.015 * d), n2); wt2 = sma(wt1, 4)
    return _sg(wt1 - wt2)


def squeeze_lb(df, n=20):                 # LazyBear Squeeze Momentum: лінійна регресія відхилення
    c = df.close
    x = c - ((df.high.rolling(n).max() + df.low.rolling(n).min()) / 2 + sma(c, n)) / 2
    idx = np.arange(n)
    val = x.rolling(n).apply(lambda y: np.polyval(np.polyfit(idx, y, 1), n - 1), raw=True)
    return _sg(val)


def _trail(c, a, key):                    # ATR trailing stop (UT Bot Alerts)
    st = np.zeros(len(c)); d = np.zeros(len(c))
    for i in range(1, len(c)):
        nl = key * a[i]
        p = st[i - 1]
        if c[i] > p and c[i - 1] > p: st[i] = max(p, c[i] - nl)
        elif c[i] < p and c[i - 1] < p: st[i] = min(p, c[i] + nl)
        elif c[i] > p: st[i] = c[i] - nl
        else: st[i] = c[i] + nl
        d[i] = 1 if c[i] > st[i] else -1
    return d


def ut_bot(df, key=1.0, n=10):
    return pd.Series(_trail(df.close.to_numpy(), np.nan_to_num(_atr(df, n).to_numpy()), key), df.index)


def ssl(df, n=10):                        # SSL Channel
    hi, lo, c = sma(df.high, n).to_numpy(), sma(df.low, n).to_numpy(), df.close.to_numpy()
    out = np.zeros(len(c))
    for i in range(1, len(c)):
        out[i] = 1 if c[i] > hi[i] else -1 if c[i] < lo[i] else out[i - 1]
    return pd.Series(out, df.index)


def chandelier(df, n=22, k=3.0):          # Chandelier Exit (everget)
    a = _atr(df, n) * k
    ls = (df.close.rolling(n).max() - a).to_numpy(); ss = (df.close.rolling(n).min() + a).to_numpy()
    c = df.close.to_numpy(); d = np.ones(len(c)); L = ls.copy(); S = ss.copy()
    for i in range(1, len(c)):
        L[i] = max(ls[i], L[i - 1]) if c[i - 1] > L[i - 1] else ls[i]
        S[i] = min(ss[i], S[i - 1]) if c[i - 1] < S[i - 1] else ss[i]
        d[i] = 1 if c[i] > S[i - 1] else -1 if c[i] < L[i - 1] else d[i - 1]
    return pd.Series(d, df.index)


def qqe(df, n=14, sf=5, qf=4.238):        # QQE (основа QQE MOD)
    c = df.close; d = c.diff()
    rsi = 100 - 100 / (1 + rma(d.clip(lower=0), n) / rma(-d.clip(upper=0), n))
    r = ema(rsi, sf).to_numpy()
    dar = ema(ema(pd.Series(np.abs(np.diff(r, prepend=r[0]))), 2 * n - 1), 2 * n - 1).to_numpy() * qf
    lb = np.zeros(len(r)); sb = np.zeros(len(r)); tr = np.zeros(len(r))
    for i in range(1, len(r)):
        nl, ns = r[i] - dar[i], r[i] + dar[i]
        lb[i] = max(lb[i - 1], nl) if r[i - 1] > lb[i - 1] and r[i] > lb[i - 1] else nl
        sb[i] = min(sb[i - 1], ns) if r[i - 1] < sb[i - 1] and r[i] < sb[i - 1] else ns
        tr[i] = 1 if r[i] > sb[i - 1] else -1 if r[i] < lb[i - 1] else tr[i - 1]
    return pd.Series(tr, df.index)


def halftrend(df, amp=2, dev=2):          # HalfTrend (everget)
    h, l, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    hma_ = sma(df.high, amp).to_numpy(); lma = sma(df.low, amp).to_numpy()
    hh = df.high.rolling(amp).max().to_numpy(); ll = df.low.rolling(amp).min().to_numpy()
    trend = np.zeros(len(c)); nt = 0; maxl = l[0]; minh = h[0]; up = dn = 0.0
    for i in range(amp, len(c)):
        trend[i] = trend[i - 1]
        if nt == 1:
            maxl = max(ll[i], maxl)
            if hma_[i] < maxl and c[i] < l[i - 1]: trend[i], nt, minh = 1, 0, hh[i]
        else:
            minh = min(hh[i], minh)
            if lma[i] > minh and c[i] > h[i - 1]: trend[i], nt, maxl = 0, 1, ll[i]
    return pd.Series(np.where(trend == 0, 1.0, -1.0), df.index)


def range_filter(df, n=100, m=3.0):       # Range Filter (DonovanWall)
    c = df.close.to_numpy()
    avrng = ema(df.close.diff().abs(), n); rng = (ema(avrng, 2 * n - 1) * m).to_numpy()
    f = c.copy(); d = np.zeros(len(c))
    for i in range(1, len(c)):
        r = np.nan_to_num(rng[i])
        f[i] = max(f[i - 1], c[i] - r) if c[i] > f[i - 1] else min(f[i - 1], c[i] + r)
        d[i] = 1 if f[i] > f[i - 1] else -1 if f[i] < f[i - 1] else d[i - 1]
    return pd.Series(d, df.index)


def hull_suite(df, n=55):
    h = wma(2 * wma(df.close, n // 2) - wma(df.close, n), int(np.sqrt(n)))
    return _sg(h - h.shift(2))


def ott(df, n=2, pct=1.4):                # Optimized Trend Tracker (Anıl Özekşi), VAR MA
    c = df.close.to_numpy(); a = 2 / (n + 1); vud = np.diff(c, prepend=c[0])
    up = pd.Series(np.where(vud > 0, vud, 0)).rolling(9).sum().to_numpy(); dn = pd.Series(np.where(vud < 0, -vud, 0)).rolling(9).sum().to_numpy()
    cmo = np.nan_to_num(np.abs((up - dn) / (up + dn)))
    var = np.zeros(len(c)); var[0] = c[0]
    for i in range(1, len(c)): var[i] = a * cmo[i] * c[i] + (1 - a * cmo[i]) * var[i - 1]
    ls = np.zeros(len(c)); ss = np.zeros(len(c)); d = np.ones(len(c))
    for i in range(1, len(c)):
        off = var[i] * pct / 100
        ls[i] = max(var[i] - off, ls[i - 1]) if var[i] > ls[i - 1] else var[i] - off
        ss[i] = min(var[i] + off, ss[i - 1]) if var[i] < ss[i - 1] else var[i] + off
        d[i] = 1 if d[i - 1] == -1 and var[i] > ss[i - 1] else -1 if d[i - 1] == 1 and var[i] < ls[i - 1] else d[i - 1]
    return pd.Series(d, df.index)


def trend_magic(df, n=20, k=1.0, an=5):   # Trend Magic (KivancOzbilgic)
    tp = (df.high + df.low + df.close) / 3
    cci = ((tp - sma(tp, n)) / (0.015 * tp.rolling(n).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True))).to_numpy()
    a = _atr(df, an).to_numpy() * k; h, l = df.high.to_numpy(), df.low.to_numpy()
    m = np.zeros(len(h)); out = np.zeros(len(h))
    for i in range(1, len(h)):
        if cci[i] >= 0: m[i] = max(l[i] - a[i], m[i - 1]) if m[i - 1] else l[i] - a[i]
        else: m[i] = min(h[i] + a[i], m[i - 1]) if m[i - 1] else h[i] + a[i]
        out[i] = 1 if cci[i] >= 0 else -1
    return pd.Series(out, df.index)


def coral(df, sm=21, cd=0.4):             # Coral Trend (LazyBear)
    c = df.close.to_numpy(); di = (sm - 1) / 2 + 1; c1 = 2 / (di + 1); c2 = 1 - c1
    c3 = 3 * (cd * cd + cd * cd * cd); c4 = -3 * (2 * cd * cd + cd + cd * cd * cd); c5 = 3 * cd + 1 + cd ** 3 + 3 * cd * cd
    i1 = i2 = i3 = i4 = i5 = i6 = c[0]; b = np.zeros(len(c))
    for i in range(len(c)):
        i1 = c1 * c[i] + c2 * i1; i2 = c1 * i1 + c2 * i2; i3 = c1 * i2 + c2 * i3
        i4 = c1 * i3 + c2 * i4; i5 = c1 * i4 + c2 * i5; i6 = c1 * i5 + c2 * i6
        b[i] = -cd ** 3 * i6 + c3 * i5 + c4 * i4 + c5 * i3
    return _sg(pd.Series(b, df.index).diff())


def waddah(df):                           # Waddah Attar Explosion
    c = df.close; m = ema(c, 20) - ema(c, 40); t1 = (m - m.shift(1)) * 150
    e = 2 * 2 * c.rolling(20).std()
    dz = rma(_atr(df, 100), 1) * 3.7
    return pd.Series(np.where((t1.abs() > e) & (e > dz), np.sign(t1), 0), df.index)


def elder_impulse(df):
    e = ema(df.close, 13); m = ema(df.close, 12) - ema(df.close, 26); h = m - ema(m, 9)
    up = (e.diff() > 0) & (h.diff() > 0); dn = (e.diff() < 0) & (h.diff() < 0)
    return pd.Series(np.where(up, 1, np.where(dn, -1, 0)), df.index)


def vfi(df, n=130, coef=0.2, vcoef=2.5):  # Volume Flow Indicator (LazyBear)
    tp = (df.high + df.low + df.close) / 3; inter = np.log(tp) - np.log(tp.shift(1))
    cutoff = coef * inter.rolling(30).std() * df.close
    vave = sma(df.volume, n).shift(1); vc = np.minimum(df.volume, vave * vcoef)
    mf = tp - tp.shift(1)
    vcp = np.where(mf > cutoff, vc, np.where(mf < -cutoff, -vc, 0))
    v = pd.Series(vcp, df.index).rolling(n).sum() / vave
    return _sg(ema(v, 5))


def smc_structure(df, L=5):               # LuxAlgo SMC: напрям останнього зламу структури (BOS/CHoCH)
    h, l, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy()
    out = np.zeros(len(c)); lh = lo = np.nan; tr = 0
    for i in range(2 * L, len(c)):
        j = i - L                         # півот підтверджується лише через L свічок
        if h[j] == h[j - L:i + 1].max(): lh = h[j]
        if l[j] == l[j - L:i + 1].min(): lo = l[j]
        if not np.isnan(lh) and c[i] > lh: tr, lh = 1, np.nan
        elif not np.isnan(lo) and c[i] < lo: tr, lo = -1, np.nan
        out[i] = tr
    return pd.Series(out, df.index)


def nadaraya(df, h=8.0, n=100):           # Nadaraya-Watson (LuxAlgo) — причинна версія (без перемальовування)
    w = np.exp(-np.arange(n) ** 2 / (2 * h * h)); w /= w.sum()
    y = df.close.rolling(n).apply(lambda x: np.dot(x[::-1], w), raw=True)
    return _sg(y.diff())


def ha_smoothed(df, n=10):                # Smoothed Heikin Ashi
    o, h, l, c = ema(df.open, n), ema(df.high, n), ema(df.low, n), ema(df.close, n)
    hc = (o + h + l + c) / 4; hcv = hc.to_numpy(); ho = np.array(o.to_numpy(), copy=True)
    for i in range(1, len(ho)): ho[i] = (ho[i - 1] + hcv[i - 1]) / 2
    return _sg(pd.Series(hcv - ho, df.index))


def twin_range(df):                       # Twin Range Filter (colinmck)
    def sr(n, m): return ema(ema(df.close.diff().abs(), n), 2 * n - 1) * m
    rng = ((sr(27, 1.6) + sr(55, 2.0)) / 2).to_numpy(); c = df.close.to_numpy(); f = c.copy(); d = np.zeros(len(c))
    for i in range(1, len(c)):
        r = np.nan_to_num(rng[i])
        f[i] = max(f[i - 1], c[i] - r) if c[i] > f[i - 1] else min(f[i - 1], c[i] + r)
        d[i] = 1 if f[i] > f[i - 1] else -1 if f[i] < f[i - 1] else d[i - 1]
    return pd.Series(d, df.index)


def zl_macd(df):                          # Zero Lag MACD
    def zl(s, n): e = ema(s, n); return 2 * e - ema(e, n)
    m = zl(df.close, 12) - zl(df.close, 26)
    return _sg(m - zl(m, 9))


def vix_fix(df, n=22, bb=20, k=2.0):      # CM Williams Vix Fix — паніка → купівля (проти)
    w = (df.close.rolling(n).max() - df.low) / df.close.rolling(n).max() * 100
    ub = sma(w, bb) + k * w.rolling(bb).std()
    return pd.Series(np.where(w >= ub, 1, 0), df.index)


def pivot_st(df, prd=2, f=3, n=10):       # Pivot Point SuperTrend (LonesomeTheBlue)
    h, l, c = df.high.to_numpy(), df.low.to_numpy(), df.close.to_numpy(); a = _atr(df, n).to_numpy()
    center = np.nan; tu = td = 0.0; tr = np.ones(len(c))
    for i in range(2 * prd, len(c)):
        j = i - prd
        piv = h[j] if h[j] == h[j - prd:i + 1].max() else l[j] if l[j] == l[j - prd:i + 1].min() else np.nan
        if not np.isnan(piv): center = piv if np.isnan(center) else (center * 2 + piv) / 3
        if np.isnan(center): continue
        up, dn = center - f * a[i], center + f * a[i]
        tu = max(up, tu) if c[i - 1] > tu else up
        td = min(dn, td) if c[i - 1] < td else dn
        tr[i] = 1 if c[i] > td else -1 if c[i] < tu else tr[i - 1]
    return pd.Series(tr, df.index)


SCRIPTS = {"WaveTrend (LazyBear)": wavetrend, "Squeeze Momentum (LazyBear)": squeeze_lb, "UT Bot Alerts": ut_bot,
           "SSL Channel": ssl, "Chandelier Exit": chandelier, "QQE": qqe, "HalfTrend": halftrend,
           "Range Filter": range_filter, "Hull Suite": hull_suite, "OTT": ott, "Trend Magic": trend_magic,
           "Coral Trend": coral, "Waddah Attar Explosion": waddah, "Elder Impulse": elder_impulse,
           "Volume Flow Indicator": vfi, "SMC структура (LuxAlgo)": smc_structure, "Nadaraya-Watson": nadaraya,
           "Smoothed Heikin Ashi": ha_smoothed, "Twin Range Filter": twin_range, "Zero Lag MACD": zl_macd,
           "Williams Vix Fix": vix_fix, "Pivot Point SuperTrend": pivot_st}


def votes(df):
    return pd.DataFrame({k: pd.Series(np.asarray(f(df), float), df.index) for k, f in SCRIPTS.items()}).fillna(0)
