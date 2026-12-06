"""Ліміт сумарного ризику (як у черепах) за правилами Bybit. python heat_test.py"""
from concurrent.futures import ProcessPoolExecutor
import bybit_real as br

br.CONFIGS.clear()
for h in (0, 0.2, 0.4, 0.6):
    br.CONFIGS[f"max 20%×10x heat{h*100:.0f}%"] = ("risk", 0.20, 10, h)
    br.CONFIGS[f"повзунок 5%×25x heat{h*100:.0f}%"] = ("margin", 0.05, 25, h)
    br.CONFIGS[f"повзунок 10%×25x heat{h*100:.0f}%"] = ("margin", 0.10, 25, h)
if __name__ == "__main__":
    sets = ["BTC+ETH+SOL", "11 монет"]
    jobs = [(st, s, c, True) for st in br.STARTS for s in sets for c in br.CONFIGS]
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(br.run, jobs))
    cur = None
    for st, s, c, _, fin, dd, n, stops, liq, err in sorted(res, key=lambda r: (r[0], r[1], r[2].split(" heat")[0], len(r[2]), r[2])):
        if (st, s) != cur:
            cur = (st, s); print(f"\n=== $105.28 з {st}, {s} (правила Bybit) ===")
        print(f"  {c:28s} {'ЛІКВІДАЦІЯ' if liq else f'${fin:,.0f}':>11}  просадка {dd:5.0f}%  угод {n}")
