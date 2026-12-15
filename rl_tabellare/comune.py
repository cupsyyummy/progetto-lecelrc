"""
Pezzi in comune tra Q-learning e SARSA.

Qui non c'è l'algoritmo (quello è in q_learning.py e sarsa.py, scritto per
intero in ciascun file apposta, così puoi leggerlo dall'alto in basso).
Qui ci sono solo gli "attrezzi":

  - crea_ambiente():   il simulatore con stati discreti e azione ripetuta;
  - epsilon_greedy():  la politica che usiamo mentre impariamo;
  - epsilon_lineare(): come scende epsilon durante l'allenamento;
  - valuta():          guida una volta con la politica greedy e misura il tempo;
  - Risultato:         tutto quello che registriamo per le curve.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from racing_sim import DiscretizeObservation, RacingEnv  # noqa: E402


# ---------------------------------------------------------------------------
# Come trasformiamo l'osservazione (7 numeri reali) in uno stato (un intero)
# ---------------------------------------------------------------------------
# Usiamo 5 raggi (a -90°, -45°, 0°, +45°, +90°), la velocità e l'angolo.
# Ogni lista contiene le SOGLIE: [0.08, 0.15] -> 3 secchielli:
#   sotto 0.08 | tra 0.08 e 0.15 | sopra 0.15
# I raggi sono divisi per 60 m, quindi 0.08 = 4.8 m e 0.15 = 9 m.
# La pista è larga 10-12 m: i raggi laterali dicono "quanto sei vicino al
# bordo", quello davanti "quanto manca alla prossima curva" (serve per frenare),
# quelli a 45° "da che parte gira la curva".
BINS_DEFAULT = [
    [0.08, 0.15],              # raggio -90° (destra): 3 secchielli
    [0.10, 0.20, 0.40],        # raggio -45°: 4
    [0.10, 0.25, 0.50],        # raggio   0° (davanti): 4
    [0.10, 0.20, 0.40],        # raggio +45°: 4
    [0.08, 0.15],              # raggio +90° (sinistra): 3
    [0.30, 0.45, 0.60, 0.75],  # velocità / 45 m/s: 5 secchielli (13.5, 20, 27, 34 m/s)
    [-0.05, 0.05],             # angolo con la pista / pi: 3 (punta a destra, dritto, a sinistra)
]
# Totale: 3*4*4*4*3*5*3 = 8640 stati, 5 azioni -> 43.200 numeri nella tabella Q.


class RipetiAzione(gym.Wrapper):
    """
    Ripete ogni azione per `k` passi del simulatore e somma le ricompense.

    Perché? Il simulatore fa 20 passi al secondo: in 1/20 di secondo lo stato
    discreto quasi non cambia, e un giro sarebbe lungo ~450 decisioni. Con
    k=4 decidiamo 5 volte al secondo: meno decisioni = la ricompensa "risale"
    più in fretta verso gli stati che l'hanno causata (meno passi di Bellman).
    È il "frame skip" che si usa anche con i videogiochi Atari.
    """

    def __init__(self, env, k: int = 4):
        super().__init__(env)
        self.k = k

    def step(self, action):
        totale = 0.0
        for _ in range(self.k):
            obs, r, terminated, truncated, info = self.env.step(action)
            totale += r
            if terminated or truncated:
                break
        return obs, totale, terminated, truncated, info


def crea_ambiente(track: str = "ovale", bins=None, ripeti: int = 4, render_mode=None, **kwargs):
    """Il simulatore pronto per l'RL tabellare: stati interi, 5 azioni."""
    env = RacingEnv(track=track, n_rays=5, discrete_set="simple", render_mode=render_mode, **kwargs)
    env = DiscretizeObservation(env, bins=bins if bins is not None else BINS_DEFAULT)
    if ripeti > 1:
        env = RipetiAzione(env, ripeti)
    return env


# ---------------------------------------------------------------------------
# Politiche
# ---------------------------------------------------------------------------
def greedy(Q: np.ndarray, s: int, rng: np.random.Generator) -> int:
    """
    L'azione con il valore Q più alto nello stato s.
    Se ce ne sono più di una a pari merito (all'inizio sono tutte 0!) ne
    scegliamo una a caso: con np.argmax sceglieremmo sempre la prima,
    e l'agente all'inizio farebbe sempre "gas".
    """
    q = Q[s]
    migliori = np.flatnonzero(q == q.max())
    return int(rng.choice(migliori))


def epsilon_greedy(Q: np.ndarray, s: int, epsilon: float, rng: np.random.Generator) -> int:
    """
    Con probabilità epsilon un'azione a caso (ESPLORAZIONE: provo cose nuove),
    altrimenti la migliore secondo Q (SFRUTTAMENTO: uso quello che so).
    """
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    return greedy(Q, s, rng)


def epsilon_lineare(episodio: int, n_episodi: int, inizio=1.0, fine=0.02, frazione=0.7) -> float:
    """Epsilon scende in linea retta da `inizio` a `fine` nel primo 70% degli episodi, poi resta fermo."""
    t = min(1.0, episodio / max(1, frazione * n_episodi))
    return inizio + t * (fine - inizio)


# ---------------------------------------------------------------------------
# Valutazione e registrazione
# ---------------------------------------------------------------------------
def valuta(env, Q: np.ndarray, seed: int = 0) -> dict:
    """
    Un episodio con la politica greedy (epsilon = 0): è "l'esame".
    Durante l'allenamento l'agente esplora, quindi i suoi tempi sono peggiori
    di quello che sa fare davvero: per misurarlo bisogna spegnere l'esplorazione.
    """
    rng = np.random.default_rng(seed)
    s, info = env.reset(seed=seed)
    G, done = 0.0, False
    while not done:
        s, r, terminated, truncated, info = env.step(greedy(Q, s, rng))
        G += r
        done = terminated or truncated
    giro = info["lap_times"][0] if info["lap_times"] else None
    if giro is not None:
        esito = f"giro in {giro:.2f} s"
    elif info["offtrack"]:
        esito = f"fuori pista al {info['progress_frac']:.0%}"
    elif info.get("wrong_way"):
        esito = "contromano"
    else:
        esito = f"tempo scaduto al {info['progress_frac']:.0%}"   # es. l'auto si è fermata
    return {"ritorno": G, "giro": giro, "progresso": info["progress_frac"], "esito": esito}


@dataclass
class Risultato:
    """Tutto quello che serve per disegnare le curve di apprendimento."""

    algoritmo: str
    track: str
    Q: np.ndarray
    ritorni: list = field(default_factory=list)       # ritorno G di ogni episodio di allenamento
    giri: list = field(default_factory=list)          # tempo del giro (None se non completato)
    epsilon: list = field(default_factory=list)
    valutazioni: list = field(default_factory=list)   # (episodio, ritorno, giro, progresso) greedy
    parametri: dict = field(default_factory=dict)

    def miglior_giro_greedy(self):
        tempi = [v[2] for v in self.valutazioni if v[2] is not None]
        return min(tempi) if tempi else None

    def salva(self, percorso: str) -> None:
        """Salva tabella Q e parametri in un .npz (per rivedere l'agente con guarda.py)."""
        os.makedirs(os.path.dirname(percorso) or ".", exist_ok=True)
        np.savez_compressed(
            percorso, Q=self.Q,
            meta=json.dumps({"algoritmo": self.algoritmo, "track": self.track, **self.parametri}),
            ritorni=np.array(self.ritorni),
            giri=np.array([np.nan if g is None else g for g in self.giri]),
            valutazioni=np.array([[e, G, np.nan if g is None else g, p] for e, G, g, p in self.valutazioni]),
        )


def carica(percorso: str):
    """Restituisce (Q, meta) da un file salvato con Risultato.salva()."""
    dati = np.load(percorso)
    return dati["Q"], json.loads(str(dati["meta"]))


# ---------------------------------------------------------------------------
# Stampa e riga di comando (uguali per tutti e due gli algoritmi)
# ---------------------------------------------------------------------------
def stampa_progresso(ris: Risultato, episodio: int, epsilon: float, esame: dict, secondi: float) -> None:
    ultimi = ris.giri[-500:]
    finiti = [g for g in ultimi if g is not None]
    print(f"[{ris.algoritmo}] ep {episodio:5d}  eps={epsilon:.2f}  "
          f"ritorno medio={np.mean(ris.ritorni[-500:]):6.1f}  giri completati={len(finiti) / len(ultimi):4.0%}  "
          f"esame greedy: {esame['esito']}  ({secondi:.0f} s)", flush=True)


def riga_di_comando(allena, nome_file: str) -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="ovale")
    ap.add_argument("--episodi", type=int, default=3000)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ripeti", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--salva", default=None, help="file .npz (default: risultati/<algo>_<pista>.npz)")
    args = ap.parse_args()

    ris = allena(track=args.track, n_episodi=args.episodi, alpha=args.alpha,
                 gamma=args.gamma, ripeti=args.ripeti, seed=args.seed)
    percorso = args.salva or f"risultati/{nome_file}_{args.track}.npz"
    ris.salva(percorso)

    _, _, giro, progresso = ris.valutazioni[-1]
    finale = f"giro in {giro:.2f} s" if giro else f"giro non completato (arrivato al {progresso:.0%})"
    migliore = ris.miglior_giro_greedy()
    visitati = int((ris.Q != 0).any(axis=1).sum())
    print(f"\nEsame finale: {finale}  | miglior esame: "
          f"{f'{migliore:.2f} s' if migliore else '-'}  | stati visitati: {visitati}/{ris.Q.shape[0]}")
    print(f"Tabella Q salvata in {percorso}. Guardala guidare con:\n"
          f"    python -m rl_tabellare.guarda {percorso}")
