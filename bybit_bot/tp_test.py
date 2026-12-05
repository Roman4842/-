"""Часткова фіксація прибутку справжнім ботом на правилах Bybit (лімітка reduce-only, maker).
python tp_test.py"""
from concurrent.futures import ProcessPoolExecutor
import research_guards as rg

VAR = {"без тейку": (0.0, 0.5), "50% на 3R": (3.0, 0.5), "50% на 2.5R": (2.5, 0.5), "67% на 3R": (3.0, 0.67)}
if __name__ == "__main__":
    jobs = [(s, "", prof, *v) for prof in ("aggressive", "max") for v in VAR.values() for s in rg.SETS]
    with ProcessPoolExecutor() as pool:
        res = list(pool.map(rg.run, jobs))
    i = 0
    for prof in ("aggressive", "max"):
        print(f"\n=== профіль {prof}, $1000, правила Bybit: річних% / просадка% / угод / виграшних% ===")
        for name in VAR:
            line = f"  {name:12s}"
            for s in rg.SETS:
                _, _, c, dd, n, w, liq = res[i]; i += 1
                line += f" | {s} {c:6.1f}% {dd:6.1f}% {n:4d} {w:3.0f}%  д/п {c/abs(dd):.2f}"
            print(line)
