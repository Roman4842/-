"""Оптимальний ризик для годинного режиму (з беззбитком) на правилах Bybit, $105.28. python volume_risk.py"""
from concurrent.futures import ProcessPoolExecutor
import volume_real as vr

vr.PROFILES.clear()
for r in (1, 2, 3, 5):
    vr.PROFILES[f"ризик {r}%×{5 if r < 3 else 10}x"] = (r / 100, 5 if r < 3 else 10)
if __name__ == "__main__":
    jobs = [(st, s, p, h) for st in vr.STARTS for s in vr.SETS for p in vr.PROFILES for h in (0.0, 0.05, 0.10)]
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(vr.run, jobs))
    cur = None
    for st, s, p, fin, dd, tpd, liq in res:
        if (st, s) != cur:
            cur = (st, s); print(f"\n=== годинний режим + беззбиток: $105.28 з {st}, {s} (правила Bybit) ===")
        print(f"  {p:26s} {'ЛІКВІДАЦІЯ' if liq else f'${fin:,.0f}':>10}   просадка {dd:5.0f}%   угод/день {tpd:.2f}")
