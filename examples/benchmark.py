"""
Misura quanti passi al secondo fa il simulatore senza grafica, su CPU.

    python examples/benchmark.py
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from racing_sim import TRACKS, RacingEnv  # noqa: E402

if __name__ == "__main__":
    n = 20_000
    for name in TRACKS:
        env = RacingEnv(track=name)
        env.reset(seed=0)
        rng = np.random.default_rng(0)
        t0 = time.perf_counter()
        for i in range(n):
            # Azioni a caso ma con tanto gas, così gli episodi non finiscono subito.
            a = 1 if i % 3 else int(rng.integers(env.action_space.n))
            _, _, term, trunc, _ = env.step(a)
            if term or trunc:
                env.reset()
        dt = time.perf_counter() - t0
        print(f"{name:8s} {n / dt:8,.0f} passi/s  (~{n / dt * env.cfg.dt / 60:.1f} minuti di guida simulata al secondo)")
