"""
Pista: geometria del circuito.

Una pista è descritta da pochi "punti di controllo" che vengono uniti da una
curva morbida (spline di Catmull-Rom chiusa). Da questa linea centrale
ricaviamo tutto il resto:

- i due bordi (sinistro e destro), spostando la linea centrale di metà
  larghezza lungo la normale;
- i checkpoint, cioè segmenti trasversali alla pista a intervalli regolari;
- il "progresso" dell'auto lungo la pista, misurato in metri dalla linea
  di partenza (serve per la ricompensa e per capire se un giro è completo).

Tutte le misure sono in metri. Il circuito è un anello chiuso: la linea di
partenza è il primo punto della linea centrale e si percorre nel verso in cui
sono elencati i punti di controllo.
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------------------
# Piste predefinite: liste di punti di controllo (x, y) in metri.
# Puoi aggiungerne di nuove: basta che la curva non sia troppo stretta
# rispetto alla larghezza (raggio di curvatura > metà larghezza), altrimenti
# il bordo interno si "incrocia" con se stesso. `Track.min_radius` lo verifica.
# ---------------------------------------------------------------------------
TRACKS: dict[str, dict] = {
    # Un ovale semplice: ottimo per i primi esperimenti con Q-learning.
    "ovale": {
        "points": [
            (0, 0), (60, 0), (80, 5), (92, 25), (80, 45), (60, 50),
            (0, 50), (-20, 45), (-32, 25), (-20, 5),
        ],
        "width": 12.0,
    },
    # Una pista a "fagiolo": curve a sinistra e una a destra verso l'interno.
    "fagiolo": {
        "points": [
            (0, 0), (50, -5), (90, 5), (112, 35), (100, 68), (75, 75),
            (55, 62), (30, 70), (0, 72), (-22, 55), (-25, 25),
        ],
        "width": 11.0,
    },
    # Più curve e una chicane: per la caccia al giro veloce (passo 4).
    "tecnico": {
        "points": [
            (0, 0), (45, -8), (85, 0), (110, 25), (110, 55), (90, 68),
            (72, 80), (72, 102), (52, 124), (15, 122), (-8, 100),
            (2, 75), (-12, 52), (-28, 25),
        ],
        "width": 10.0,
    },
}


def _catmull_rom_closed(points: np.ndarray, samples_per_segment: int = 40) -> np.ndarray:
    """Interpola una curva chiusa e morbida che passa per tutti i punti."""
    n = len(points)
    t = np.linspace(0.0, 1.0, samples_per_segment, endpoint=False)[:, None]
    t2, t3 = t * t, t * t * t
    out = []
    for i in range(n):
        p0, p1, p2, p3 = points[i - 1], points[i], points[(i + 1) % n], points[(i + 2) % n]
        # Formula standard di Catmull-Rom (tensione 0.5).
        seg = 0.5 * (
            2 * p1
            + (-p0 + p2) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
            + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
        )
        out.append(seg)
    return np.vstack(out)


def _resample_closed(poly: np.ndarray, step: float) -> np.ndarray:
    """Ricampiona una polilinea chiusa con punti equidistanti (circa `step` metri)."""
    closed = np.vstack([poly, poly[:1]])
    seg_len = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]
    n = max(8, int(round(total / step)))
    targets = np.linspace(0.0, total, n, endpoint=False)
    x = np.interp(targets, cum, closed[:, 0])
    y = np.interp(targets, cum, closed[:, 1])
    return np.stack([x, y], axis=1)


class Track:
    """Un circuito chiuso con bordi, checkpoint e misura del progresso."""

    def __init__(
        self,
        control_points,
        width: float = 12.0,
        n_checkpoints: int = 12,
        resolution: float = 2.0,
        name: str = "custom",
    ):
        self.name = name
        self.width = float(width)
        self.half_width = self.width / 2.0

        pts = np.asarray(control_points, dtype=np.float64)
        dense = _catmull_rom_closed(pts)
        # Linea centrale: punti equidistanti, il punto 0 è la linea di partenza.
        self.center = _resample_closed(dense, resolution)
        n = len(self.center)

        # Segmenti della linea centrale: dal punto i al punto i+1 (chiuso).
        nxt = np.roll(self.center, -1, axis=0)
        self.seg_vec = nxt - self.center
        self.seg_len = np.linalg.norm(self.seg_vec, axis=1)
        self.seg_dir = self.seg_vec / self.seg_len[:, None]
        # Distanza percorsa (metri) all'inizio di ogni segmento.
        self.cum_len = np.concatenate([[0.0], np.cumsum(self.seg_len)[:-1]])
        self.length = float(self.seg_len.sum())

        # Tangente in ogni punto (media dei segmenti adiacenti) e normale a sinistra.
        tangent = self.seg_dir + np.roll(self.seg_dir, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        self.tangent = tangent
        self.normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)  # ruotata di +90°

        # Bordi: polilinee chiuse.
        self.left = self.center + self.normal * self.half_width
        self.right = self.center - self.normal * self.half_width

        # Tutti i segmenti dei bordi in due array (inizi A, fine B):
        # li usano i sensori a raggi per calcolare le intersezioni.
        a = np.vstack([self.left, self.right])
        b = np.vstack([np.roll(self.left, -1, axis=0), np.roll(self.right, -1, axis=0)])
        self.wall_a = a
        self.wall_b = b
        # Copie ripetute 3 volte di ciascun bordo: servono a `sensors.nearby_walls`
        # per prendere una finestra attorno all'auto con una semplice fetta.
        self.left_ext_a = np.tile(self.left, (3, 1))
        self.left_ext_b = np.tile(np.roll(self.left, -1, axis=0), (3, 1))
        self.right_ext_a = np.tile(self.right, (3, 1))
        self.right_ext_b = np.tile(np.roll(self.right, -1, axis=0), (3, 1))

        # Checkpoint: indici equispaziati della linea centrale (lo 0 è il traguardo).
        self.n_checkpoints = int(n_checkpoints)
        self.checkpoint_idx = np.linspace(0, n, self.n_checkpoints, endpoint=False).astype(int)
        self.checkpoint_s = self.cum_len[self.checkpoint_idx]  # posizione in metri

        # Copie "ripetute 3 volte" dei dati dei segmenti, usate da `project`.
        self._cx, self._cy = np.tile(self.center[:, 0], 3), np.tile(self.center[:, 1], 3)
        self._ux, self._uy = np.tile(self.seg_dir[:, 0], 3), np.tile(self.seg_dir[:, 1], 3)
        self._ln = np.tile(self.seg_len, 3)
        # Direzione di ogni segmento in radianti (per l'osservazione heading_err).
        self.seg_heading = np.arctan2(self.seg_dir[:, 1], self.seg_dir[:, 0])

        # Angolo della pista alla partenza (per orientare l'auto).
        self.start_pos = self.center[0].copy()
        self.start_heading = float(np.arctan2(self.tangent[0, 1], self.tangent[0, 0]))

    # ------------------------------------------------------------------
    @classmethod
    def from_name(cls, name: str, **kwargs) -> "Track":
        """Crea una delle piste predefinite in TRACKS."""
        if name not in TRACKS:
            raise ValueError(f"Pista sconosciuta '{name}'. Disponibili: {list(TRACKS)}")
        spec = TRACKS[name]
        kwargs.setdefault("width", spec["width"])
        return cls(spec["points"], name=name, **kwargs)

    # ------------------------------------------------------------------
    def project(self, pos, hint: int | None = None, window: int = 6):
        """
        Proietta una posizione sulla linea centrale.

        Restituisce (s, lateral, seg_index):
          s        -> metri percorsi dalla partenza lungo la pista, in [0, length)
          lateral  -> distanza con segno dalla linea centrale (+ = a sinistra)
          seg      -> indice del segmento più vicino

        Se passi `hint` (il segmento del passo precedente) cerca solo lì vicino:
        è molto più veloce, ed evita di "saltare" su un tratto di pista vicino
        ma lontano in termini di percorso.
        """
        px, py = float(pos[0]), float(pos[1])
        n = len(self.center)
        if hint is None:
            lo, hi = n, 2 * n                    # tutti i segmenti
        else:
            lo, hi = hint + n - window, hint + n + window + 1
        # Fette degli array "ripetuti 3 volte": niente indici modulo n, più veloce.
        cx, cy = self._cx[lo:hi], self._cy[lo:hi]
        ux, uy, ln = self._ux[lo:hi], self._uy[lo:hi], self._ln[lo:hi]

        rx, ry = px - cx, py - cy                       # vettori punto -> auto
        t = np.minimum(np.maximum(rx * ux + ry * uy, 0.0), ln)   # proiezione sul segmento, limitata
        qx, qy = rx - ux * t, ry - uy * t               # dal punto proiettato all'auto
        d2 = qx * qx + qy * qy
        k = int(np.argmin(d2))
        seg = (lo + k) % n

        s = (self.cum_len[seg] + float(t[k])) % self.length
        # Segno: prodotto vettoriale direzione x (auto - punto) -> + se a sinistra.
        cross = float(ux[k] * ry[k] - uy[k] * rx[k])
        lateral = math.sqrt(float(d2[k])) * (1.0 if cross >= 0 else -1.0)
        return float(s), lateral, seg

    def heading_at(self, seg: int) -> float:
        """Direzione della pista (radianti) sul segmento `seg`."""
        return float(self.seg_heading[seg])

    def min_radius(self) -> float:
        """Raggio di curvatura minimo della linea centrale (metri). Utile per validare piste nuove."""
        ang = np.arctan2(self.seg_dir[:, 1], self.seg_dir[:, 0])
        dang = np.abs((np.diff(np.concatenate([ang, ang[:1]])) + np.pi) % (2 * np.pi) - np.pi)
        dang = np.maximum(dang, 1e-9)
        return float(np.min(self.seg_len / dang))

    def bounds(self):
        """(xmin, ymin, xmax, ymax) dell'intera pista, bordi compresi."""
        allp = np.vstack([self.left, self.right])
        return (*allp.min(axis=0), *allp.max(axis=0))
