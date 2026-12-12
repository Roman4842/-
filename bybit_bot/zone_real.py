"""Справжній бот volume + самонавчання з фільтрами зони обсягу і настрою новин (BybitSim, $105.28, плече до 25x).
python zone_real.py"""
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import intraday as it
from grow_max import SPECS

SETS = {"BTC": ["BTCUSDT"], "BTC+ETH": ["BTCUSDT", "ETHUSDT"],
        "ADA+AVAX+LTC": ["ADAUSDT", "AVAXUSDT", "LTCUSDT"], "DOT+BCH+ADA": ["DOTUSDT", "BCHUSDT", "ADAUSDT"],
        "6 монет": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT", "LINKUSDT"],
        "BTC+ETH+SOL": ["BTCUSDT", "ETHUSDT", "SOLUSDT"], "XRP+DOGE+LINK": ["XRPUSDT", "DOGEUSDT", "LINKUSDT"]}
CBK = {"zone_days": 30, "zone_out_mult": 0.5, "cb_streak": 2, "cb_cool_h": 24, "cb_week": 0.05, "cb_month": 0.08}
Z = {"zone_days": 30, "zone_out_mult": 0.5}
VARS = {"BTC: без самонавч., без зп": (0.12, {**Z, "learn_months": 0}),
        "BTC: без самонавч., зп": (0.12, {**CBK, "learn_months": 0}),
        "BTC: самонавч., без зп": (0.12, Z),
        "BTC: без самонавч., без зп, сесія": (0.12, {**Z, "learn_months": 0, "sess_from": 7, "sess_to": 21}),
        "бот зараз (зона+зп)": (0.12, CBK),
        "бот + сесія 07–21 UTC": (0.12, {**CBK, "sess_from": 7, "sess_to": 21}),
        "зп: скіл (2 збитки→24г, тиж 5%, міс 8%)": (0.12, {"zone_days": 30, "zone_out_mult": 0.5, "cb_streak": 2, "cb_cool_h": 24, "cb_week": 0.05, "cb_month": 0.08}),
        "зп: 2 збитки→72г": (0.12, {"zone_days": 30, "zone_out_mult": 0.5, "cb_streak": 2, "cb_cool_h": 72}),
        "зп: 3 збитки→тиждень": (0.12, {"zone_days": 30, "zone_out_mult": 0.5, "cb_streak": 3, "cb_cool_h": 168}),
        "зп: тиждень −18%": (0.12, {"zone_days": 30, "zone_out_mult": 0.5, "cb_week": 0.18}),
        "зп: місяць −25%": (0.12, {"zone_days": 30, "zone_out_mult": 0.5, "cb_month": 0.25}),
        "зона + новини проти ×0.5": (0.12, {"zone_days": 30, "zone_out_mult": 0.5, "news": "x", "news_against_mult": 0.5}),
        "зона + новини проти пропуск": (0.12, {"zone_days": 30, "zone_out_mult": 0.5, "news": "x", "news_against_mult": 0.0}),
        "зона ×0.5, 8%": (0.08, {"zone_days": 30, "zone_out_mult": 0.5}),
        "зона ×0.5, 10%": (0.10, {"zone_days": 30, "zone_out_mult": 0.5}),
        "зона ×0.5, 12%, тепло 36%": (0.12, {"zone_days": 30, "zone_out_mult": 0.5, "max_heat": 0.36}),
        "без зони, 12%": (0.12, {}), "зона: порожнеча ×0.5, 12%": (0.12, {"zone_days": 30, "zone_out_mult": 0.5}),
        "зона: порожнеча пропуск, 12%": (0.12, {"zone_days": 30, "zone_out_mult": 0.0}),
        "зона: порожнеча ×0.5, 15%": (0.15, {"zone_days": 30, "zone_out_mult": 0.5}),
        "зона: порожнеча пропуск, 18%": (0.18, {"zone_days": 30, "zone_out_mult": 0.0})}


def run(args):
    start, setname, var = args
    import bot as botmod
    from bot import Bot, PARAMS
    from sim import BybitSim
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    syms = SETS[setname]; risk, kw = VARS[var]
    if kw.get("news"):
        import json
        S = pd.Series({pd.Timestamp(x["date"]): x["normalized"] for x in
                       json.load(open("data/eodhd/btc_sent.json"))["BTC-USD.CC"]})
        kw = {**kw, "news": lambda day: S.get(pd.Timestamp(day))}
    data = {s: it.load_h(s) for s in syms}
    ex = BybitSim(data, 105.28, specs=SPECS, bar_hours=1.0)
    b = Bot(ex, symbols=syms, params=Params(**{**PARAMS.to_dict(), "risk_per_trade": risk, "max_leverage": 25}),
            dry_run=False, state_file=None, use_limit=False, mode="volume", vol_min_body=2.05, vol_min_brk=1.02,
            **{"learn_months": 6, **kw})
    for t in data[syms[0]].index:
        ex.advance(t)
        if t >= pd.Timestamp(start):
            b.step()
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve); eq = eq[eq.index >= start]
    y = eq.resample("YE").last(); y = pd.concat([pd.Series([105.28], [eq.index[0]]), y]).pct_change().dropna()
    return args, eq.iloc[-1], eq.min(), (eq / eq.cummax() - 1).min() * 100, len(ex.trades), ex.liquidated, \
        "  ".join(f"{d.year}: {x*100:+.0f}%" for d, x in y.items())


import sys
if __name__ == "__main__":
    which = sys.argv[1:] or list(SETS)
    def ok(s, v):
        if s == "6 монет": return True
        return v.startswith("BTC:")
    jobs = [(st, s, v) for st in ("2024-01-01", "2025-01-01") for s in which for v in VARS if ok(s, v)]
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(run, jobs))
    cur = None
    for (st, s, v), fin, low, dd, n, liq, ys in res:
        if (st, s) != cur:
            cur = (st, s); print(f"\n=== {s}, з {st} до 2026-12-05 (BybitSim, $105.28) ===")
        print(f"  {v:30s} {'ЛІКВІДАЦІЯ' if liq else f'${fin:,.0f}':>9}  найнижче ${low:5,.0f}  просадка {dd:4.0f}%  угод {n:3d}  [{ys}]")
