"""
Guida a mano con la tastiera, per provare la pista e la fisica.

    python -m racing_sim.play                 # pista "ovale"
    python -m racing_sim.play --track tecnico --laps 3

Comandi:  frecce SU/GIU = gas/freno,  SINISTRA/DESTRA = sterzo,
          R = ricomincia,  ESC = esci.

Usa la modalità continua, ma i tasti danno sempre valori pieni (-1, 0, +1).
Così vedi con i tuoi occhi quanto è difficile il problema che l'agente
dovrà imparare. Il tuo tempo migliore è un buon riferimento da battere!
"""

from __future__ import annotations

import argparse

import pygame

from .env import RacingEnv
from .track import TRACKS


def main():
    parser = argparse.ArgumentParser(description="Guida l'auto con la tastiera")
    parser.add_argument("--track", default="ovale", choices=list(TRACKS))
    parser.add_argument("--laps", type=int, default=3)
    args = parser.parse_args()

    env = RacingEnv(track=args.track, action_mode="continuous", laps=args.laps,
                    max_steps=100_000, render_mode="human")
    env.reset()
    running = True
    while running:
        keys = pygame.key.get_pressed()
        steer = float(keys[pygame.K_LEFT]) - float(keys[pygame.K_RIGHT])
        throttle = float(keys[pygame.K_UP]) - float(keys[pygame.K_DOWN])
        _, _, terminated, truncated, info = env.step([steer, throttle])

        for event in env._renderer.last_events:
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                env.reset()

        if info["lap_completed"]:
            print(f"Giro {info['lap']}: {info['last_lap_time']:.2f} s "
                  f"(migliore {info['best_lap_time']:.2f} s)")
        if terminated or truncated:
            if info["offtrack"]:
                print("Fuori pista! Si ricomincia.")
            elif info["wrong_way"]:
                print("Contromano! Si ricomincia.")
            else:
                print("Gara finita: tempi", [round(t, 2) for t in info["lap_times"]])
            env.reset()
    env.close()


if __name__ == "__main__":
    main()
