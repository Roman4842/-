"""Розгін $100 на всіх великих монетах: справжній бот + симулятор Bybit
(мінімальні ордери, перевірка маржі, ліквідація). python grow_max.py
"""
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from backtest import load_csv
from bot import PARAMS, Bot
from sim import SimExchange
from strategy import Params

S = lambda step, mn: {"qty_step": step, "min_qty": mn, "tick": "0.0001", "min_notional": 5.0}
SPECS = {"BTCUSDT": S("0.001", 0.001), "ETHUSDT": S("0.01", 0.01), "SOLUSDT": S("0.1", 0.1),
         "XRPUSDT": S("1", 1), "DOGEUSDT": S("1", 1), "ADAUSDT": S("1", 1), "LTCUSDT": S("0.1", 0.1),
         "LINKUSDT": S("0.1", 0.1), "AVAXUSDT": S("0.1", 0.1), "DOTUSDT": S("0.1", 0.1), "BCHUSDT": S("0.01", 0.01)}
SETS = {
    "тільки BTC": ["BTCUSDT"],
    "BTC+ETH+SOL": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
    "ETH+SOL": ["ETHUSDT", "SOLUSDT"],
    "11 великих": list(SPECS),
}
PROFILES = {"10%": (0.10, 10, 0.50), "20%": (0.20, 10, 0.75), "30%": (0.30, 10, 0.95)}
STARTS = ["2021-01-01", "2023-01-01", "2025-01-01"]


def run(args):
    start, setname, prof, min_order, maker = args
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    import bot as botmod
    risk, lev, halt = PROFILES[prof]
    botmod.MAX_DRAWDOWN = halt
    syms = SETS[setname]
    p = Params(**{**PARAMS.to_dict(), "risk_per_trade": risk, "max_leverage": lev})
    data = {s: load_csv(f"data/{s}_1d.csv", start=str(pd.Timestamp(start) - pd.Timedelta(days=400)), end="2026-12-05")
            for s in syms}
    data = {s: d for s, d in data.items() if len(d)}
    ex = SimExchange(data, 100.0, specs=SPECS, maker_entry=maker)
    bot = Bot(ex, symbols=syms, params=p, dry_run=False, state_file=None, allow_min_order=min_order, use_limit=False)
    ex_data_syms = set(data)
    bot.symbols = [s for s in syms if s in ex_data_syms]
    n_err = n_skip = 0
    for t in sorted(set().union(*[set(d.index) for d in data.values()])):
        ex.advance(t)
        if t >= pd.Timestamp(start):
            acts = bot.step()
            n_err += sum(a["action"] == "error" for a in acts)
            n_skip += sum(a["action"] == "skip_small" for a in acts)
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve)
    eq = eq[eq.index >= start]
    return dict(start=start, set=setname, prof=prof, min_order=min_order, maker=maker, final=eq.iloc[-1],
                dd=(eq / eq.cummax() - 1).min() * 100, trades=len(ex.trades), skip=n_skip, err=n_err, liq=ex.liquidated)


if __name__ == "__main__":
    jobs = [(st, s, p, mo, mk) for st in STARTS for s in SETS for p in PROFILES for mo in (False, True) for mk in (False, True)]
    with ProcessPoolExecutor() as ex:
        res = pd.DataFrame(list(ex.map(run, jobs, chunksize=2)))
    res.to_csv("grow_max_results.csv", index=False)
    for st in STARTS:
        print(f"\n=== $100 з {st} до 04.12.2026 ===")
        g = res[res.start == st]
        for _, x in g.iterrows():
            print(f"  {x.set:12s} ризик {x.prof:4s} мін.ордер {'ТАК' if x.min_order else 'ні ':3s} {'ліміт ' if x.maker else 'ринок'} → ${x.final:9,.0f}  "
                  f"просадка {x.dd:5.0f}%  угод {x.trades:3d}  пропущено {x.skip:4d}  відмов біржі {x.err:3d} {'ЛІКВІДАЦІЯ' if x.liq else ''}")
