"""
L'ambiente Gymnasium: RacingEnv.

Questo è il "mondo" con cui parla l'agente, con l'interfaccia standard:

    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)

Ad ogni passo (dt = 0.05 s, cioè 20 passi al secondo):
  1. l'azione viene tradotta in (sterzo, gas/freno);
  2. l'auto si muove secondo la fisica di car.py;
  3. calcoliamo quanto è avanzata lungo la pista (progresso);
  4. leggiamo i sensori a raggi -> nuova osservazione;
  5. calcoliamo la ricompensa e se l'episodio è finito.

OSSERVAZIONE (vettore float32, tutti i valori normalizzati):
  obs[0 : n_rays]   distanza dal bordo per ogni raggio, in [0, 1] (1 = libero fino a ray_length)
  obs[n_rays]       velocità / max_speed, in [0, 1]
  obs[n_rays + 1]   angolo tra muso dell'auto e direzione della pista / pi, in [-1, 1]
                    (0 = dritto lungo la pista, + = l'auto punta a sinistra)
  Con `env.obs_names` hai i nomi di ogni componente.

AZIONI:
  action_mode="continuous" -> Box(2): [sterzo, gas_freno], entrambi in [-1, 1]
                              sterzo +1 = sinistra; gas_freno >0 gas, <0 freno.
  action_mode="discrete"   -> Discrete(n): una tabella di combinazioni fisse,
                              vedi DISCRETE_ACTIONS ("full" = 9 azioni, "simple" = 5).

RICOMPENSA (configurabile con RewardConfig):
  + progress    per ogni metro percorso in avanti (scalato: un giro intero = 100)
  - time        piccola penalità a ogni passo (spinge ad andare veloce)
  - offtrack    penalità se esci di pista (l'episodio termina)
  + lap_bonus   bonus quando completi un giro
  + checkpoint  bonus (opzionale, 0 di default) a ogni checkpoint

FINE EPISODIO:
  terminated = True  se esci di pista, se vai contromano per troppo, o se
                     completi `laps` giri.
  truncated  = True  se superi `max_steps` passi (tempo scaduto).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .car import Car, CarParams
from .sensors import cast_rays, nearby_walls
from .track import Track


# Tabelle delle azioni discrete: (sterzo, gas_freno).
DISCRETE_ACTIONS = {
    "full": [
        (0.0, 0.0),    # 0: niente (lascia andare)
        (0.0, 1.0),    # 1: gas
        (0.0, -1.0),   # 2: freno
        (1.0, 0.0),    # 3: sinistra
        (-1.0, 0.0),   # 4: destra
        (1.0, 1.0),    # 5: gas + sinistra
        (-1.0, 1.0),   # 6: gas + destra
        (1.0, -1.0),   # 7: freno + sinistra
        (-1.0, -1.0),  # 8: freno + destra
    ],
    # Meno azioni = tabella Q più piccola: comodo per Q-learning/SARSA.
    "simple": [
        (0.0, 1.0),    # 0: gas
        (1.0, 0.5),    # 1: sinistra con un po' di gas
        (-1.0, 0.5),   # 2: destra con un po' di gas
        (0.0, -1.0),   # 3: freno
        (0.0, 0.0),    # 4: niente
    ],
}


@dataclass
class RewardConfig:
    """Pesi della ricompensa. Giocaci nel passo 4 (reward shaping)!"""

    progress_per_lap: float = 100.0   # ricompensa totale per percorrere un giro intero
    time_penalty: float = 0.05        # sottratta a ogni passo (20 passi = 1 s -> -1 al secondo)
    offtrack_penalty: float = 20.0    # sottratta quando esci di pista
    lap_bonus: float = 50.0           # aggiunta quando completi un giro
    checkpoint_bonus: float = 0.0     # aggiunta a ogni checkpoint (ricompensa "sparsa" opzionale)
    wrongway_limit: float = 15.0      # metri contromano dopo cui l'episodio termina


@dataclass
class EnvConfig:
    """Tutte le impostazioni dell'ambiente in un posto solo."""

    track: str = "ovale"                       # nome di una pista in tracks.TRACKS
    action_mode: str = "discrete"              # "discrete" oppure "continuous"
    discrete_set: str = "full"                 # "full" (9 azioni) o "simple" (5 azioni)
    n_rays: int = 7                            # numero di sensori a raggi
    ray_fov_deg: float = 180.0                 # ampiezza del ventaglio (da -90° a +90°)
    ray_length: float = 60.0                   # portata dei raggi (m)
    dt: float = 0.05                           # secondi per passo
    max_steps: int = 3000                      # 150 s di gara al massimo
    laps: int = 1                              # giri da completare per finire l'episodio
    random_start: bool = False                 # parti da un punto a caso della pista?
    n_checkpoints: int = 12
    fast_rays: bool = True                     # usa solo i bordi vicini (più veloce)
    reward: RewardConfig = field(default_factory=RewardConfig)
    car: CarParams = field(default_factory=CarParams)


class RacingEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None, **kwargs):
        """
        Puoi passare un EnvConfig oppure direttamente i campi come parole chiave:
            RacingEnv(track="fagiolo", action_mode="continuous")
        """
        super().__init__()
        cfg = config or EnvConfig()
        for k, v in kwargs.items():
            if not hasattr(cfg, k):
                raise TypeError(f"Opzione sconosciuta: {k}")
            setattr(cfg, k, v)
        self.cfg = cfg
        self.render_mode = render_mode

        self.track = Track.from_name(cfg.track, n_checkpoints=cfg.n_checkpoints)
        self.car = Car(cfg.car)

        # --- Spazio delle azioni ---
        if cfg.action_mode == "discrete":
            self.action_table = np.array(DISCRETE_ACTIONS[cfg.discrete_set], dtype=np.float64)
            self.action_space = spaces.Discrete(len(self.action_table))
        elif cfg.action_mode == "continuous":
            self.action_table = None
            self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        else:
            raise ValueError("action_mode deve essere 'discrete' o 'continuous'")

        # --- Spazio delle osservazioni ---
        half = math.radians(cfg.ray_fov_deg) / 2
        self.ray_angles = np.linspace(-half, half, cfg.n_rays) if cfg.n_rays > 1 else np.zeros(1)
        n_obs = cfg.n_rays + 2
        low = np.zeros(n_obs, dtype=np.float32)
        low[-1] = -1.0
        high = np.ones(n_obs, dtype=np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self.obs_names = [f"ray_{math.degrees(a):+.0f}" for a in self.ray_angles] + ["speed", "heading_err"]

        self.best_lap_time: float | None = None   # resta tra un reset e l'altro
        self._renderer = None
        self._last_rays = np.full(cfg.n_rays, cfg.ray_length)

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        tr = self.track
        if self.cfg.random_start:
            seg = int(self.np_random.integers(len(tr.center)))
        else:
            seg = 0
        x, y = tr.center[seg]
        self.car.reset(float(x), float(y), tr.heading_at(seg), speed=0.0)

        s, _, seg = tr.project(self.car.pos)
        self._seg = seg
        self._s = s                       # posizione lungo la pista (0..length)
        self._start_s = s
        self.progress = 0.0               # metri percorsi in avanti dalla partenza (può calare)
        self.steps = 0
        self.time = 0.0                   # tempo di gara (s)
        self.lap = 0                      # giri completati
        self.lap_start_time = 0.0
        self.last_lap_time: float | None = None
        self.lap_times: list[float] = []
        # Checkpoint espressi come "metri da percorrere dalla partenza".
        # L'ultimo (= traguardo) è a una lunghezza intera di pista.
        rel = np.sort((tr.checkpoint_s - self._start_s) % tr.length)
        rel = rel[rel > 1e-6]
        self._cp_rel = np.append(rel, tr.length)
        self.next_cp = 0                  # indice del prossimo checkpoint da passare
        self.offtrack = False

        obs = self._observe()
        if self.render_mode == "human":
            self.render()
        return obs, self._info()

    # ------------------------------------------------------------------
    def step(self, action):
        cfg, rc, tr = self.cfg, self.cfg.reward, self.track

        steer, throttle = self._action_to_controls(action)
        self.car.step(steer, throttle, cfg.dt)
        self.steps += 1
        self.time += cfg.dt

        # --- Progresso lungo la pista ---------------------------------
        s, lateral, seg = tr.project(self.car.pos, hint=self._seg)
        ds = s - self._s
        # Il traguardo è dove s torna da `length` a 0: "srotoliamo" il salto.
        if ds > tr.length / 2:
            ds -= tr.length
        elif ds < -tr.length / 2:
            ds += tr.length
        self._s, self._seg = s, seg
        self.progress += ds

        reward = rc.progress_per_lap * ds / tr.length - rc.time_penalty
        terminated = False
        lap_done = False

        # --- Checkpoint e giri ----------------------------------------
        lap_base = self.lap * tr.length
        while self.progress >= lap_base + self._cp_rel[self.next_cp]:
            reward += rc.checkpoint_bonus
            self.next_cp += 1
            if self.next_cp == len(self._cp_rel):     # passato il traguardo
                lap_done = True
                self.lap += 1
                self.next_cp = 0
                self.last_lap_time = self.time - self.lap_start_time
                self.lap_times.append(self.last_lap_time)
                self.lap_start_time = self.time
                if self.best_lap_time is None or self.last_lap_time < self.best_lap_time:
                    self.best_lap_time = self.last_lap_time
                reward += rc.lap_bonus
                lap_base = self.lap * tr.length
                if self.lap >= cfg.laps:
                    terminated = True
                break

        # --- Uscita di pista e contromano -----------------------------
        self.offtrack = abs(lateral) > tr.half_width
        if self.offtrack:
            reward -= rc.offtrack_penalty
            terminated = True
        wrong_way = self.progress < (self.lap * tr.length) - rc.wrongway_limit
        if wrong_way:
            terminated = True
        truncated = (not terminated) and self.steps >= cfg.max_steps

        obs = self._observe()
        info = self._info()
        info["lap_completed"] = lap_done
        info["wrong_way"] = wrong_way
        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    def _action_to_controls(self, action):
        if self.action_table is not None:
            steer, throttle = self.action_table[int(action)]
        else:
            a = np.asarray(action, dtype=np.float64).reshape(-1)
            steer, throttle = float(np.clip(a[0], -1, 1)), float(np.clip(a[1], -1, 1))
        return float(steer), float(throttle)

    def _observe(self) -> np.ndarray:
        cfg, tr, car = self.cfg, self.track, self.car
        if cfg.fast_rays:
            wa, wb = nearby_walls(tr, self._seg, reach=1.6 * cfg.ray_length + tr.width)
        else:
            wa, wb = tr.wall_a, tr.wall_b
        rays = cast_rays(car.pos, car.heading, self.ray_angles, wa, wb, cfg.ray_length)
        self._last_rays = rays
        err = (car.heading - tr.heading_at(self._seg) + math.pi) % (2 * math.pi) - math.pi
        obs = np.empty(cfg.n_rays + 2, dtype=np.float32)
        obs[: cfg.n_rays] = rays / cfg.ray_length
        obs[cfg.n_rays] = car.speed / car.p.max_speed
        obs[cfg.n_rays + 1] = err / math.pi
        return obs

    def _info(self) -> dict:
        return {
            "time": self.time,                         # tempo di gara (s)
            "lap": self.lap,                           # giri completati
            "lap_time": self.time - self.lap_start_time,  # tempo del giro in corso
            "last_lap_time": self.last_lap_time,
            "best_lap_time": self.best_lap_time,
            "lap_times": list(self.lap_times),
            "progress": self.progress,                 # metri in avanti dalla partenza
            "progress_frac": self.progress / self.track.length,
            "speed": self.car.speed,                   # m/s
            "next_checkpoint": self.next_cp,
            "offtrack": self.offtrack,
        }

    # ------------------------------------------------------------------
    def render(self):
        if self.render_mode is None:
            return None
        if self._renderer is None:
            from .render import Renderer   # import "pigro": senza grafica pygame non serve
            self._renderer = Renderer(self.track, human=(self.render_mode == "human"),
                                      fps=self.metadata["render_fps"])
        return self._renderer.draw(self)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
