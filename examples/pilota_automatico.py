"""
Un pilota automatico scritto a mano (NON è RL): serve come riferimento.

Guarda un punto della linea centrale qualche metro più avanti e sterza
verso quello ("pure pursuit"); frena se la curva in arrivo è stretta.
Usa informazioni che l'agente RL non ha (la geometria della pista), quindi
è un buon "avversario" da battere: se il tuo agente fa un tempo migliore,
ha imparato davvero a guidare.

    python examples/pilota_automatico.py --track fagiolo           # solo tempi
    python examples/pilota_automatico.py --track fagiolo --render  # con finestra
"""

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from racing_sim import TRACKS, RacingEnv  # noqa: E402


def autopilot(env, lookahead=12.0, grip_margin=0.75):
    """Restituisce l'azione continua [sterzo, gas_freno] per lo stato attuale."""
    tr, car = env.track, env.car
    n = len(tr.center)
    step_len = tr.length / n

    # Punto bersaglio: `lookahead` metri avanti lungo la linea centrale.
    k = (env._seg + int(lookahead / step_len)) % n
    tx, ty = tr.center[k]
    angle_to_target = math.atan2(ty - car.y, tx - car.x) - car.heading
    angle_to_target = (angle_to_target + math.pi) % (2 * math.pi) - math.pi
    steer = float(np.clip(angle_to_target / car.p.max_steer * 2.0, -1, 1))

    # Velocità sicura: guarda la curva più stretta nei prossimi metri.
    # v_max = sqrt(a_lat * R), con un margine.
    brake_dist = car.speed ** 2 / (2 * car.p.brake_decel) + 15.0
    ahead = int(brake_dist / step_len) + 2
    idx = (env._seg + np.arange(ahead)) % n
    ang = np.arctan2(tr.seg_dir[idx, 1], tr.seg_dir[idx, 0])
    dang = np.abs((np.diff(ang) + np.pi) % (2 * np.pi) - np.pi)
    radius = step_len / np.maximum(dang.max(initial=1e-6), 1e-6)
    v_safe = math.sqrt(grip_margin * car.p.max_lateral_accel * radius)
    throttle = 1.0 if car.speed < v_safe else -1.0
    return [steer, throttle]


def run(track, laps=3, render=False):
    env = RacingEnv(track=track, action_mode="continuous", laps=laps,
                    render_mode="human" if render else None)
    env.reset(seed=0)
    total = 0.0
    while True:
        _, r, term, trunc, info = env.step(autopilot(env))
        total += r
        if term or trunc:
            break
    env.close()
    return info, total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default=None, choices=list(TRACKS))
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()
    for name in [args.track] if args.track else list(TRACKS):
        info, total = run(name, args.laps, args.render)
        esito = "fuori pista" if info["offtrack"] else f"{info['lap']} giri"
        print(f"{name:8s} {esito:12s} tempi: {[round(t, 2) for t in info['lap_times']]}  "
              f"ricompensa totale: {total:.1f}")
