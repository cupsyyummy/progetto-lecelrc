"""
Sensori a raggi ("lidar" semplificato).

Dall'auto partono alcuni raggi a angoli fissi rispetto al muso (es. -90°,
-45°, 0°, +45°, +90°). Per ognuno calcoliamo la distanza dal primo bordo
della pista che incontra, fino a una distanza massima. Sono le "orecchie"
dell'agente: vede la pista solo attraverso questi numeri.

Il calcolo è vettorizzato con NumPy: tutti i raggi contro tutti i segmenti
dei bordi in un colpo solo, senza cicli Python. È la parte più costosa di
ogni passo di simulazione, quindi conta che sia veloce.
"""

from __future__ import annotations

import numpy as np


def cast_rays(
    origin,
    heading: float,
    angles: np.ndarray,
    wall_a: np.ndarray,
    wall_b: np.ndarray,
    max_dist: float,
) -> np.ndarray:
    """
    Restituisce un array (n_raggi,) con la distanza dal bordo per ogni raggio.

    origin   : (x, y) dell'auto
    heading  : direzione dell'auto (rad)
    angles   : angoli dei raggi rispetto al muso (rad), shape (R,)
    wall_a/b : inizi e fine dei segmenti dei bordi, shape (W, 2)
    max_dist : se un raggio non incontra nulla entro questa distanza, vale max_dist

    Matematica: un raggio è P + t*D (t >= 0), un segmento è A + u*(B-A) con
    u in [0, 1]. Mettendo a sistema e risolvendo con i prodotti vettoriali 2D:
        t = cross(A-P, E) / cross(D, E)
        u = cross(A-P, D) / cross(D, E)          con E = B - A
    C'è intersezione se il denominatore non è zero, t >= 0 e 0 <= u <= 1.
    """
    ox, oy = float(origin[0]), float(origin[1])
    ang = heading + angles
    dx = np.cos(ang)[:, None]           # (R, 1)  direzione di ogni raggio
    dy = np.sin(ang)[:, None]

    ex = wall_b[:, 0] - wall_a[:, 0]    # (W,)    vettore di ogni segmento
    ey = wall_b[:, 1] - wall_a[:, 1]
    apx = wall_a[:, 0] - ox             # (W,)    da auto a inizio segmento
    apy = wall_a[:, 1] - oy

    num_t = apx * ey - apy * ex         # (W,)    non dipende dal raggio: calcolato una volta
    denom = dx * ey - dy * ex           # (R, W)  cross(D, E)
    num_u = apx * dy - apy * dx         # (R, W)
    # Per evitare divisioni dove non serve, controlliamo i segni:
    # t >= 0 e 0 <= u <= 1  equivale a  num/denom nei limiti giusti.
    with np.errstate(divide="ignore", invalid="ignore"):
        t = num_t / denom
        u = num_u / denom
    hit = (t >= 0.0) & (u >= 0.0) & (u <= 1.0)     # denom = 0 -> t = inf/nan -> scartato da sotto
    t = np.where(hit, t, max_dist)
    return np.minimum(t.min(axis=1), max_dist)


def nearby_walls(track, seg: int, reach: float):
    """
    Restituisce solo i segmenti di bordo entro `reach` metri (misurati lungo
    la pista) dal segmento `seg`: di solito meno della metà di tutti i bordi,
    quindi `cast_rays` lavora meno.

    Perché è sicuro: l'auto è dentro la pista, quindi ogni raggio colpisce per
    forza prima un bordo del tratto di pista in cui si trova. Quel punto è a
    meno di `ray_length` in linea d'aria, e lungo una curva la distanza
    "lungo la pista" è al massimo ~1.6 volte tanto (mezzo cerchio: pi/2).
    Il test `test_fast_rays_match_full_rays` verifica che i risultati coincidano.
    """
    n = len(track.center)
    k = int(np.ceil(reach / (track.length / n)))
    if 2 * k + 1 >= n:
        return track.wall_a, track.wall_b
    # I bordi sono salvati "ripetuti tre volte" (vedi Track): così la
    # finestra attorno a `seg` è sempre una fetta contigua, senza copie lente.
    lo, hi = seg + n - k, seg + n + k + 1
    a = np.concatenate([track.left_ext_a[lo:hi], track.right_ext_a[lo:hi]])
    b = np.concatenate([track.left_ext_b[lo:hi], track.right_ext_b[lo:hi]])
    return a, b
