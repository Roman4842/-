"""Виходи для об'ємного пробою (годинні свічки). Варіанти зафіксовані заздалегідь. python research_exits_h.py"""
import research_smc as rs

B = dict(n=96, max_bars=120, vol_mult=3.0)
rs.VARIANTS.clear()
rs.VARIANTS.update({
    "база (стоп 2ATR, вихід 120г)": ("strat_breakout", B),
    "трейлінг 2ATR": ("strat_breakout", {**B, "bt": {"trail_k": 2.0}}),
    "трейлінг 3ATR": ("strat_breakout", {**B, "bt": {"trail_k": 3.0}}),
    "трейлінг 3ATR, без виходу за часом": ("strat_breakout", {**B, "max_bars": 10**6, "bt": {"trail_k": 3.0}}),
    "трейлінг 4ATR, без виходу за часом": ("strat_breakout", {**B, "max_bars": 10**6, "bt": {"trail_k": 4.0}}),
    "беззбиток після +1R": ("strat_breakout", {**B, "bt": {"be_r": 1.0}}),
    "беззбиток після +2R": ("strat_breakout", {**B, "bt": {"be_r": 2.0}}),
    "трейлінг 3ATR + беззбиток +1R": ("strat_breakout", {**B, "bt": {"trail_k": 3.0, "be_r": 1.0}}),
    "вихід 240г": ("strat_breakout", {**B, "max_bars": 240}),
    "трейлінг 3ATR, вихід 240г": ("strat_breakout", {**B, "max_bars": 240, "bt": {"trail_k": 3.0}}),
})
if __name__ == "__main__":
    import sys
    sys.argv = ["x"]
    exec(open("research_smc.py").read().split('if __name__ == "__main__":')[1].replace("\n    ", "\n"), {**rs.__dict__})
