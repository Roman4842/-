"""Справжній бот у годинному режимі volume на правилах Bybit, $105.28, як bybit_real.py для денного.
python volume_real.py"""
import logging
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

import intraday as it
from grow_max import SPECS

SETS = {"BTC+ETH+SOL": ["BTCUSDT", "ETHUSDT", "SOLUSDT"], "11 монет": list(SPECS)}
PROFILES = {"safe 2%×2x": (0.02, 2), "moderate 5%×5x": (0.05, 5), "aggressive 10%×10x": (0.10, 10),
            "max 20%×10x": (0.20, 10)}
STARTS = ["2023-01-01", "2025-01-01"]


def run(args):
    start, setname, prof, *heat = args
    flt = heat[1] if len(heat) > 1 else {}
    import bot as botmod
    from bot import Bot, PARAMS
    from sim import BybitSim
    from strategy import Params
    logging.getLogger("bot").setLevel(logging.CRITICAL)
    botmod.MAX_DRAWDOWN = 0.99
    syms = SETS[setname]
    data = {s: it.load_h(s) for s in syms}
    data = {s: d[d.index >= pd.Timestamp(start) - pd.Timedelta(days=60)] for s, d in data.items()}
    r, lev = PROFILES[prof]
    ex = BybitSim(data, 105.28, specs=SPECS, bar_hours=1.0)
    b = Bot(ex, symbols=syms, params=Params(**{**PARAMS.to_dict(), "risk_per_trade": r, "max_leverage": lev}),
            dry_run=False, state_file=None, use_limit=False, mode="volume", max_heat=heat[0] if heat else 0.0, **flt)
    for t in data[syms[0]].index:
        ex.advance(t)
        if t >= pd.Timestamp(start):
            b.step()
            if ex.liquidated:
                break
    eq = pd.Series(ex.equity_curve); eq = eq[eq.index >= start]
    days = (eq.index[-1] - eq.index[0]).days
    return start, setname, prof + (f" heat{heat[0]*100:.0f}%" if heat and heat[0] else "") + (" " + ",".join(f"{k[4:]}={x}" for k, x in flt.items()) if flt else ""), eq.iloc[-1], (eq / eq.cummax() - 1).min() * 100, len(ex.trades) / days, ex.liquidated


if __name__ == "__main__":
    jobs = [(st, s, p) for st in STARTS for s in SETS for p in PROFILES]
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(run, jobs))
    cur = None
    for st, s, p, fin, dd, tpd, liq in res:
        if (st, s) != cur:
            cur = (st, s); print(f"\n=== годинний режим volume: $105.28 з {st}, {s} (правила Bybit) ===")
        print(f"  {p:20s} {'ЛІКВІДАЦІЯ' if liq else f'${fin:,.0f}':>10}   просадка {dd:5.0f}%   угод/день {tpd:.2f}")
