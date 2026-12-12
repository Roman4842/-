"""Фільтр імпульсу справжнім ботом на правилах Bybit, BTC+ETH+SOL, $105.28. python volume_filter_real.py"""
from concurrent.futures import ProcessPoolExecutor
import volume_real as vr

FILTERS = {"без фільтра": {}, "тіло≥2.05": {"vol_min_body": 2.05},
           "тіло≥2.05+пробій≥1.02": {"vol_min_body": 2.05, "vol_min_brk": 1.02}}
vr.PROFILES.clear()
vr.PROFILES.update({"2%×5x": (0.02, 5), "3%×10x": (0.03, 10), "5%×10x": (0.05, 10), "8%×10x": (0.08, 10)})
if __name__ == "__main__":
    jobs = [(st, "BTC+ETH+SOL", p, 0.0, f) for st in vr.STARTS for f in FILTERS.values() for p in vr.PROFILES]
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(vr.run, jobs))
    for (st, s, p, fin, dd, tpd, liq) in res:
        print(f"{st}  {p:48s} {'ЛІКВІДАЦІЯ' if liq else f'${fin:,.0f}':>9}  просадка {dd:5.0f}%  угод/день {tpd:.2f}")
