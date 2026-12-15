"""
Fisica dell'auto (vista dall'alto, 2D).

Usiamo il "modello a bicicletta cinematico": l'auto è vista come una bici con
una ruota davanti che sterza e una dietro fissa. È semplice ma abbastanza
realistico per un gioco di corse:

- l'acceleratore spinge, il freno rallenta, l'aria e il rotolamento frenano
  sempre un po' (quindi esiste una velocità massima);
- più sterzi, più l'auto gira, ma la curva che puoi fare è limitata
  dall'aderenza: se entri in curva troppo veloce l'auto "sottosterza"
  (gira meno di quanto chiedi) e finisce fuori pista.

Quest'ultimo punto è ciò che rende interessante il problema per l'RL:
per fare il giro più veloce bisogna imparare a frenare prima delle curve.

Unità: metri, secondi, radianti. Gli angoli crescono in senso antiorario.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class CarParams:
    """Parametri fisici. Cambiali per rendere l'auto più facile o più difficile."""

    wheelbase: float = 2.6          # distanza tra gli assi (m)
    length: float = 4.2             # solo per il disegno (m)
    width: float = 1.9              # solo per il disegno (m)
    max_steer: float = 0.55         # angolo massimo delle ruote anteriori (rad, ~31°)
    engine_accel: float = 9.0       # accelerazione a gas pieno (m/s²)
    brake_decel: float = 18.0       # decelerazione a freno pieno (m/s²)
    drag: float = 0.0055            # resistenza dell'aria: decel = drag * v² (dà v_max ≈ 40 m/s)
    rolling: float = 0.6            # attrito di rotolamento (m/s²), sempre presente
    max_lateral_accel: float = 13.0  # aderenza: accelerazione laterale massima (m/s²)
    max_speed: float = 45.0         # limite di sicurezza (m/s), usato anche per normalizzare


class Car:
    """Stato dell'auto + un metodo `step` che la fa avanzare di `dt` secondi."""

    def __init__(self, params: CarParams | None = None):
        self.p = params or CarParams()
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0   # direzione in cui punta l'auto (rad)
        self.speed = 0.0     # velocità in avanti (m/s), mai negativa: niente retromarcia
        self.steer = 0.0     # angolo attuale delle ruote (rad), per il disegno

    def reset(self, x: float, y: float, heading: float, speed: float = 0.0) -> None:
        self.x, self.y, self.heading, self.speed, self.steer = x, y, heading, speed, 0.0

    def step(self, steer_cmd: float, throttle_cmd: float, dt: float) -> None:
        """
        Avanza la simulazione di `dt` secondi.

        steer_cmd    in [-1, 1]: -1 = tutto a destra, +1 = tutto a sinistra
        throttle_cmd in [-1, 1]: >0 = gas (frazione), <0 = freno (frazione)
        """
        p = self.p
        steer_cmd = max(-1.0, min(1.0, steer_cmd))
        throttle_cmd = max(-1.0, min(1.0, throttle_cmd))

        # --- Velocità longitudinale --------------------------------------
        if throttle_cmd >= 0:
            accel = throttle_cmd * p.engine_accel
        else:
            accel = throttle_cmd * p.brake_decel          # negativo = frenata
        accel -= p.drag * self.speed * self.speed         # aria
        accel -= p.rolling if self.speed > 0 else 0.0     # rotolamento
        self.speed = min(max(self.speed + accel * dt, 0.0), p.max_speed)

        # --- Sterzata, limitata dall'aderenza -----------------------------
        # Modello a bicicletta: velocità di rotazione = v * tan(sterzo) / passo.
        # L'accelerazione laterale vale v * omega; se supera l'aderenza
        # massima riduciamo omega (sottosterzo: l'auto "allarga" la curva).
        self.steer = steer_cmd * p.max_steer
        omega = self.speed * math.tan(self.steer) / p.wheelbase
        if self.speed > 1e-6:
            omega_max = p.max_lateral_accel / self.speed
            omega = max(-omega_max, min(omega_max, omega))
        self.heading = (self.heading + omega * dt + math.pi) % (2 * math.pi) - math.pi

        # --- Posizione ----------------------------------------------------
        self.x += self.speed * math.cos(self.heading) * dt
        self.y += self.speed * math.sin(self.heading) * dt

    @property
    def pos(self) -> tuple[float, float]:
        return (self.x, self.y)
