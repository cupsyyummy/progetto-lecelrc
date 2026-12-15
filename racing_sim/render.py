"""
Disegno con pygame (usato solo se render_mode non è None).

- "human":     apre una finestra e disegna a 20 fps
- "rgb_array": disegna su una superficie in memoria e restituisce
               un array (altezza, larghezza, 3) di uint8, utile per i video.

Lo sfondo con la pista viene disegnato una volta sola e poi riusato:
a ogni frame ridisegniamo solo auto, raggi e scritte.
"""

from __future__ import annotations

import math
import os

import numpy as np

# Nasconde il messaggio di benvenuto di pygame.
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

GRASS = (46, 110, 52)
ASPHALT = (70, 70, 74)
BORDER = (235, 235, 235)
CHECKPOINT = (240, 200, 60)
CAR = (220, 40, 40)
RAY = (90, 200, 255)
TEXT = (255, 255, 255)


class Renderer:
    def __init__(self, track, human: bool = True, size=(900, 700), fps: int = 20, margin: int = 30):
        self.track = track
        self.human = human
        self.fps = fps
        self.size = size
        if human:
            pygame.display.init()
            pygame.display.set_caption(f"Circuito: {track.name}")
            self.screen = pygame.display.set_mode(size)
            self.clock = pygame.time.Clock()
        else:
            self.screen = pygame.Surface(size)
            self.clock = None
        pygame.font.init()
        self.font = pygame.font.SysFont("monospace", 16, bold=True)
        self.last_events = []

        # Trasformazione mondo (metri) -> schermo (pixel), mantenendo le proporzioni.
        xmin, ymin, xmax, ymax = track.bounds()
        sx = (size[0] - 2 * margin) / (xmax - xmin)
        sy = (size[1] - 2 * margin) / (ymax - ymin)
        self.scale = min(sx, sy)
        # Centra la pista nella finestra.
        self.ox = (size[0] - self.scale * (xmax - xmin)) / 2 - self.scale * xmin
        self.oy = (size[1] - self.scale * (ymax - ymin)) / 2 + self.scale * ymax
        self.background = self._draw_background()

    def to_screen(self, x, y):
        # L'asse y dello schermo va verso il basso: lo ribaltiamo.
        return (self.ox + self.scale * x, self.oy - self.scale * y)

    def _draw_background(self):
        tr = self.track
        bg = pygame.Surface(self.size)
        bg.fill(GRASS)
        n = len(tr.center)
        L = [self.to_screen(*p) for p in tr.left]
        R = [self.to_screen(*p) for p in tr.right]
        # Asfalto: un quadrilatero per ogni tratto della linea centrale.
        for i in range(n):
            j = (i + 1) % n
            pygame.draw.polygon(bg, ASPHALT, [L[i], L[j], R[j], R[i]])
        pygame.draw.lines(bg, BORDER, True, L, 2)
        pygame.draw.lines(bg, BORDER, True, R, 2)
        # Checkpoint (gialli) e traguardo (bianco, più spesso).
        for k, idx in enumerate(tr.checkpoint_idx):
            color, w = (BORDER, 4) if k == 0 else (CHECKPOINT, 1)
            pygame.draw.line(bg, color, L[idx], R[idx], w)
        return bg

    def draw(self, env):
        if self.human:
            # Gestisce gli eventi della finestra, altrimenti il sistema la considera bloccata.
            # Gli eventi restano in `last_events`, così play.py può leggere i tasti premuti.
            self.last_events = pygame.event.get()
            for event in self.last_events:
                if event.type == pygame.QUIT:
                    self.close()
                    raise SystemExit
        surf = self.screen
        surf.blit(self.background, (0, 0))
        car, tr = env.car, self.track

        # Raggi dei sensori.
        cx, cy = self.to_screen(car.x, car.y)
        for ang, dist in zip(env.ray_angles, env._last_rays):
            a = car.heading + ang
            ex, ey = self.to_screen(car.x + dist * math.cos(a), car.y + dist * math.sin(a))
            pygame.draw.line(surf, RAY, (cx, cy), (ex, ey), 1)
            pygame.draw.circle(surf, RAY, (int(ex), int(ey)), 3)

        # Prossimo checkpoint evidenziato.
        rel_s = (env._start_s + env._cp_rel[env.next_cp]) % tr.length
        idx = int(np.searchsorted(tr.cum_len, rel_s - 1e-6)) % len(tr.center)
        pygame.draw.line(surf, (255, 120, 0), self.to_screen(*tr.left[idx]),
                         self.to_screen(*tr.right[idx]), 3)

        # Auto: un rettangolo ruotato (ingrandito un po' per vederlo meglio).
        hl, hw = car.p.length * 0.75, car.p.width * 0.75
        c, s = math.cos(car.heading), math.sin(car.heading)
        corners = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
        pts = [self.to_screen(car.x + c * dx - s * dy, car.y + s * dx + c * dy) for dx, dy in corners]
        pygame.draw.polygon(surf, CAR, pts)
        nose = self.to_screen(car.x + c * hl, car.y + s * hl)
        pygame.draw.circle(surf, (255, 255, 0), (int(nose[0]), int(nose[1])), 3)

        # Scritte: tempi e velocità.
        def fmt(t):
            return "--" if t is None else f"{t:6.2f}s"

        lines = [
            f"giro {env.lap + 1}/{env.cfg.laps}   tempo giro {fmt(env.time - env.lap_start_time)}",
            f"ultimo {fmt(env.last_lap_time)}   migliore {fmt(env.best_lap_time)}",
            f"velocita {car.speed * 3.6:5.1f} km/h   progresso {100 * env.progress / tr.length:5.1f}%",
        ]
        for i, text in enumerate(lines):
            surf.blit(self.font.render(text, True, TEXT), (10, 8 + 20 * i))

        if self.human:
            pygame.display.flip()
            self.clock.tick(self.fps)
            return None
        return np.transpose(pygame.surfarray.array3d(surf), (1, 0, 2)).copy()

    def close(self):
        if self.human:
            pygame.display.quit()
