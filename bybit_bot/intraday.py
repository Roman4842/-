"""Внутрішньоденний рушій бектесту (годинні/15-хв свічки) + стратегії Smart Money Concepts.
Ордери: вхід ринком (наступне відкриття, taker+прослизання) або лімітом (maker, діє N свічок);
стоп — ринковий (taker+прослизання), ціль — лімітна (maker), вихід за часом — ринковий.
Якщо в одній свічці зачеплені і стоп, і ціль — вважаємо, що спершу стоп (песимістично).
Ризик на угоду — частка капіталу монети до стопу, плече ≤ max_lev."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TAKER, MAKER, SLIP, FUND_8H = 0.00055, 0.0002, 0.0005, 0.0001
# лімітка вважається виконаною лише якщо ціна пройшла КРІЗЬ неї на THROUGH (черга ордерів)
THROUGH = 0.0005


def load_h(sym: str, rule: str | None = None) -> pd.DataFrame:
    h = pd.read_csv(f"data/intraday/{sym}_1h.csv", parse_dates=["timestamp"]).set_index("timestamp")
    if rule:
        h = h.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return h


def atr(df, n=24):
    pc = df.close.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def daily_trend(df, n=50):
    """+1/−1: закриття ПОПЕРЕДНЬОГО завершеного дня над/під EMA(n) денних закриттів."""
    d = df.close.resample("1D").last().dropna()
    t = np.sign(d - d.ewm(span=n, adjust=False).mean()).shift(1)
    return t.reindex(df.index, method="ffill").fillna(0)


@dataclass
class Sig:
    side: int        # +1/−1
    entry: float     # ціна лімітки; nan = ринком на наступному відкритті
    stop: float
    target: float    # nan = без цілі
    valid: int = 1   # скільки свічок живе лімітка
    max_bars: int = 48


def backtest(df: pd.DataFrame, signals: dict[int, Sig], risk=0.01, max_lev=5.0, bar_hours=1.0, start=None, end=None,
             trail_k=0.0, be_r=0.0, atr_n=24):
    """trail_k>0: трейлінг-стоп close − trail_k×ATR (лише підтягується); be_r>0: стоп у беззбиток після +be_r R."""
    """signals: {індекс свічки: Sig} — сигнал на закритті свічки, ордер діє з наступної."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a_arr = atr(df, atr_n).to_numpy() if trail_k else None
    idx = df.index
    cash, pos, pend = 1000.0, None, None
    eq, trades = [], []
    fund = FUND_8H * bar_hours / 8
    lo_i = max(idx.searchsorted(pd.Timestamp(start)) if start else 0, 1)
    hi_i = idx.searchsorted(pd.Timestamp(end)) if end else len(idx)

    def close(px, kind, i):
        nonlocal cash, pos
        if kind == "target":
            fee = MAKER
        else:
            fee, px = TAKER, px * (1 - SLIP * pos["side"])
        pnl = pos["side"] * pos["qty"] * (px - pos["entry"]) - pos["qty"] * px * fee
        cash += pnl
        trades.append((idx[pos["i0"]], idx[i], pos["side"], (pos["pnl"] + pnl) / pos["risk"], kind))
        pos = None

    for i in range(lo_i, hi_i):
        if pend is not None and pos is None:
            s, left = pend
            filled = None
            if np.isnan(s.entry):
                filled, fee = o[i] * (1 + SLIP * s.side), TAKER
            elif (s.side > 0 and l[i] <= s.entry * (1 - THROUGH)) or (s.side < 0 and h[i] >= s.entry * (1 + THROUGH)):
                filled, fee = (min(o[i], s.entry) if s.side > 0 else max(o[i], s.entry)), MAKER
            if filled is not None:
                pend = None
                dist = s.side * (filled - s.stop)
                if dist > 0 and cash > 0:
                    qty = min(cash * risk / dist, cash * max_lev / filled)
                    f = qty * filled * fee
                    pos = dict(side=s.side, qty=qty, entry=filled, stop=s.stop, target=s.target, age=0, dist=dist,
                               maxb=s.max_bars, i0=i, pnl=-f, risk=cash * risk)
                    cash -= f
            else:
                pend = (s, left - 1) if left > 1 else None
        if pos is not None:
            sd = pos["side"]
            if (sd > 0 and l[i] <= pos["stop"]) or (sd < 0 and h[i] >= pos["stop"]):
                close(min(o[i], pos["stop"]) if sd > 0 else max(o[i], pos["stop"]), "stop", i)
            elif (pos["i0"] < i and not np.isnan(pos["target"])     # у свічці входу ціль не рахуємо (порядок невідомий)
                  and ((sd > 0 and h[i] >= pos["target"] * (1 + THROUGH)) or (sd < 0 and l[i] <= pos["target"] * (1 - THROUGH)))):
                close(max(o[i], pos["target"]) if sd > 0 else min(o[i], pos["target"]), "target", i)
        if pos is not None:
            f = pos["qty"] * c[i] * fund
            cash -= f
            pos["pnl"] -= f
            pos["age"] += 1
            if pos["age"] >= pos["maxb"]:
                close(c[i], "time", i)
        if pos is not None:   # керування стопом по закриттю свічки (як бот: раз на годину)
            sd = pos["side"]
            if be_r and sd * (c[i] - pos["entry"]) >= be_r * pos["dist"]:
                pos["stop"] = max(pos["stop"], pos["entry"]) if sd > 0 else min(pos["stop"], pos["entry"])
            if trail_k:
                ns = c[i] - sd * trail_k * a_arr[i]
                pos["stop"] = max(pos["stop"], ns) if sd > 0 else min(pos["stop"], ns)
        eq.append(cash + (pos["side"] * pos["qty"] * (c[i] - pos["entry"]) if pos else 0.0))
        s = signals.get(i)
        if s is not None and pos is None and pend is None:
            pend = (s, s.valid)
    e = pd.Series(eq, index=idx[lo_i:hi_i])
    t = pd.DataFrame(trades, columns=["entry", "exit", "side", "R", "kind"])
    return e, t


# ============================================================== стратегії (сигнали)
NAN = float("nan")


def strat_breakout(df, n=48, stop_atr=2.0, rr=NAN, max_bars=72, vol_mult=0.0, trend=True,
                   min_body=0.0, min_brk=0.0):
    """Пробій N-годинного каналу в бік денного тренду; стоп stop_atr×ATR; ціль rr×R або вихід за часом.
    vol_mult>0: лише якщо обсяг свічки пробою > vol_mult × середній обсяг за n свічок («зайшли великі гроші»)."""
    a, tr = atr(df).to_numpy(), daily_trend(df).to_numpy()
    if not trend:
        tr = np.where(np.isnan(tr), 0, 1.0) * 0 + 1
    o_ = df.open.to_numpy()
    vok = (df.volume > vol_mult * df.volume.rolling(n).mean().shift(1)).to_numpy() if vol_mult else np.ones(len(df), bool)
    hi = df.high.rolling(n).max().shift(1).to_numpy()
    lo = df.low.rolling(n).min().shift(1).to_numpy()
    c = df.close.to_numpy()
    out = {}
    for i in range(n + 1, len(df)):
        if not vok[i]:
            continue
        # «імпульс» (displacement): тіло свічки ≥ min_body×ATR і закриття за рівнем ≥ min_brk×ATR
        if min_body and abs(c[i] - o_[i]) < min_body * a[i]:
            continue
        for sd, cond in ((1, c[i] > hi[i] + min_brk * a[i] and tr[i] > 0),
                         (-1, c[i] < lo[i] - min_brk * a[i] and (tr[i] < 0 or not trend))):
            if cond:
                st = c[i] - sd * stop_atr * a[i]
                out[i] = Sig(sd, NAN, st, c[i] + sd * rr * stop_atr * a[i] if rr == rr else NAN, 1, max_bars)
    return out


def strat_sweep(df, n=24, rr=2.0, max_bars=48, with_trend=True):
    """SMC «зняття ліквідності»: свічка проколює мінімум/максимум попередніх n годин (де стоять стопи
    натовпу) і закривається назад усередині → вхід у протилежний бік. Стоп за хвостом."""
    a, tr = atr(df).to_numpy(), daily_trend(df).to_numpy()
    lo = df.low.rolling(n).min().shift(1).to_numpy()
    hi = df.high.rolling(n).max().shift(1).to_numpy()
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    out = {}
    for i in range(n + 1, len(df)):
        if l[i] < lo[i] and c[i] > lo[i] and (not with_trend or tr[i] > 0):
            st = l[i] - 0.1 * a[i]
            out[i] = Sig(1, NAN, st, c[i] + rr * (c[i] - st), 1, max_bars)
        elif h[i] > hi[i] and c[i] < hi[i] and (not with_trend or tr[i] < 0):
            st = h[i] + 0.1 * a[i]
            out[i] = Sig(-1, NAN, st, c[i] - rr * (st - c[i]), 1, max_bars)
    return out


def strat_fvg(df, rr=2.0, valid=12, max_bars=48, min_gap_atr=0.3):
    """SMC Fair Value Gap: імпульсна свічка лишає розрив між high[i-2] і low[i] (для росту).
    Лімітка на повернення до верху розриву, стоп під низом розриву, лише за денним трендом."""
    a, tr = atr(df).to_numpy(), daily_trend(df).to_numpy()
    h, l = df.high.to_numpy(), df.low.to_numpy()
    out = {}
    for i in range(3, len(df)):
        if tr[i] > 0 and l[i] - h[i - 2] > min_gap_atr * a[i]:
            e, st = l[i], h[i - 2] - 0.1 * a[i]
            out[i] = Sig(1, e, st, e + rr * (e - st), valid, max_bars)
        elif tr[i] < 0 and l[i - 2] - h[i] > min_gap_atr * a[i]:
            e, st = h[i], l[i - 2] + 0.1 * a[i]
            out[i] = Sig(-1, e, st, e - rr * (st - e), valid, max_bars)
    return out


def strat_vwap(df, rr=2.0, stop_atr=1.5, valid=6, max_bars=24):
    """Відкат до денного VWAP (середня ціна з обсягом, з початку доби UTC) за денним трендом: лімітка на VWAP."""
    a, tr = atr(df).to_numpy(), daily_trend(df).to_numpy()
    tp = (df.high + df.low + df.close) / 3
    day = df.index.normalize()
    vw = ((tp * df.volume).groupby(day).cumsum() / df.volume.groupby(day).cumsum()).to_numpy()
    c = df.close.to_numpy()
    out = {}
    for i in range(30, len(df)):
        if tr[i] > 0 and c[i] > vw[i] + 0.5 * a[i]:
            out[i] = Sig(1, vw[i], vw[i] - stop_atr * a[i], vw[i] + rr * stop_atr * a[i], valid, max_bars)
        elif tr[i] < 0 and c[i] < vw[i] - 0.5 * a[i]:
            out[i] = Sig(-1, vw[i], vw[i] + stop_atr * a[i], vw[i] - rr * stop_atr * a[i], valid, max_bars)
    return out


def load_15(sym: str) -> pd.DataFrame:
    return pd.read_csv(f"data/intraday/{sym}_15m.csv", parse_dates=["timestamp"]).set_index("timestamp")


def on_finer(signals: dict[int, Sig], coarse: pd.DataFrame, fine: pd.DataFrame, k: int = 4) -> dict[int, Sig]:
    """Перенести сигнали з годинних свічок на 15-хвилинні: сигнал на закритті години → остання
    15-хв свічка цієї години; строк дії лімітки і вихід за часом × k."""
    pos = fine.index.get_indexer(coarse.index + pd.Timedelta(minutes=60 - 60 // k))
    out = {}
    for i, s in signals.items():
        j = pos[i]
        if j >= 0:
            out[j] = Sig(s.side, s.entry, s.stop, s.target, s.valid * k, s.max_bars * k)
    return out
