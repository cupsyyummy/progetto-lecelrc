"""
Discretizzazione delle osservazioni, per l'RL tabellare (Q-learning, SARSA).

Una tabella Q ha una riga per ogni stato, quindi gli stati devono essere un
numero finito. Le nostre osservazioni invece sono numeri reali. Soluzione:
dividiamo ogni componente in pochi "secchielli" (bin) e combiniamo gli
indici dei secchielli in un unico intero.

Esempio con 3 componenti e bins = [3, 3, 4]:
    obs = [0.12, 0.80, 0.55]  ->  secchielli (0, 2, 2)
    stato = 0 * (3*4) + 2 * 4 + 2 = 10       (su 3*3*4 = 36 stati possibili)

Attenzione all'"esplosione" degli stati: 7 raggi con 5 bin ciascuno sono già
5^7 = 78.125 stati. Meglio usare pochi raggi e pochi bin all'inizio.

Uso tipico:
    env = RacingEnv(n_rays=5, discrete_set="simple")
    env = DiscretizeObservation(env, bins=[3, 3, 3, 3, 3, 4, 3])
    obs, info = env.reset()       # obs ora è un intero in [0, env.observation_space.n)
    Q = np.zeros((env.observation_space.n, env.action_space.n))
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class Discretizer:
    """
    Trasforma un vettore reale in un intero, componente per componente.

    bins: per ogni componente, o un numero (secchielli uguali tra low e high)
          o una lista di soglie interne, es. [0.1, 0.3, 0.6] -> 4 secchielli.
          Le soglie a mano sono utili per i raggi: conta di più distinguere
          "muro vicinissimo" da "muro vicino" che "lontano" da "lontanissimo".
    """

    def __init__(self, low, high, bins):
        low = np.asarray(low, dtype=np.float64)
        high = np.asarray(high, dtype=np.float64)
        if len(bins) != len(low):
            raise ValueError(f"Servono {len(low)} valori in bins, ricevuti {len(bins)}")
        self.edges = []
        for lo, hi, b in zip(low, high, bins):
            if np.isscalar(b):
                # b secchielli uguali -> b-1 soglie interne.
                self.edges.append(np.linspace(lo, hi, int(b) + 1)[1:-1])
            else:
                self.edges.append(np.asarray(sorted(b), dtype=np.float64))
        self.sizes = np.array([len(e) + 1 for e in self.edges])
        self.n_states = int(np.prod(self.sizes))
        # Pesi per combinare gli indici (come le cifre di un numero in base mista).
        self._mult = np.concatenate([np.cumprod(self.sizes[::-1])[::-1][1:], [1]]).astype(np.int64)

    def bucket(self, obs) -> np.ndarray:
        """Indice del secchiello per ogni componente."""
        return np.array([np.searchsorted(e, x, side="right") for e, x in zip(self.edges, obs)])

    def encode(self, obs) -> int:
        return int(np.dot(self.bucket(obs), self._mult))

    def decode(self, state: int) -> tuple:
        """Dall'intero torna agli indici dei secchielli (utile per capire la tabella Q)."""
        out = []
        for m in self._mult:
            out.append(state // m)
            state %= m
        return tuple(int(v) for v in out)


class DiscretizeObservation(gym.ObservationWrapper):
    """Wrapper Gymnasium: l'osservazione diventa un intero (spaces.Discrete)."""

    def __init__(self, env, bins):
        super().__init__(env)
        box = env.observation_space
        self.discretizer = Discretizer(box.low, box.high, bins)
        self.observation_space = spaces.Discrete(self.discretizer.n_states)

    def observation(self, obs):
        return self.discretizer.encode(obs)
