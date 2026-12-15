"""
Riscaldamento: Q-learning e SARSA su "Cliff Walking" (il precipizio).

È l'esempio 6.6 del libro di Sutton e Barto, il modo più chiaro per vedere
la differenza tra i due algoritmi. Una griglia 4 x 12:

    . . . . . . . . . . . .
    . . . . . . . . . . . .
    . . . . . . . . . . . .
    S C C C C C C C C C C G

Parti da S, devi arrivare a G. Ogni passo vale -1. Le caselle C sono il
precipizio: se ci cadi prendi -100 e torni a S. Ci sono 48 stati e 4 azioni
(su, destra, giù, sinistra): la tabella Q è 48 x 4, la puoi stampare tutta.

Con epsilon = 0.1 fisso (l'agente fa un'azione a caso una volta su dieci):
  - Q-learning impara la strada più corta, rasente al precipizio
    (giusto per la politica greedy), ma DURANTE l'allenamento ogni tanto
    un'azione a caso lo butta giù: il suo ritorno medio è peggiore;
  - SARSA tiene conto che lui stesso a volte sbaglia, e impara una strada
    più lunga ma lontana dal bordo: ritorno medio migliore.

È esattamente quello che succede in pista con i muri al posto del precipizio.

    python -m rl_tabellare.cliff

Usa le STESSE funzioni di aggiornamento del simulatore di corse
(aggiorna_q_learning e aggiorna_sarsa): l'algoritmo non sa niente di auto.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from .comune import epsilon_greedy
from .q_learning import aggiorna_q_learning
from .sarsa import aggiorna_sarsa

FRECCE = "^>v<"   # azioni di CliffWalking: 0 su, 1 destra, 2 giù, 3 sinistra


def crea_cliff():
    for versione in ("CliffWalking-v1", "CliffWalking-v0"):   # il nome dipende dalla versione di gymnasium
        try:
            return gym.make(versione)
        except gym.error.Error:
            pass
    raise RuntimeError("CliffWalking non trovato in gymnasium")


def allena(algoritmo, n_episodi=500, alpha=0.5, gamma=1.0, epsilon=0.1, seed=0):
    rng = np.random.default_rng(seed)
    env = crea_cliff()
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    ritorni = []
    for _ in range(n_episodi):
        s, _ = env.reset(seed=int(rng.integers(2**31)))
        a = epsilon_greedy(Q, s, epsilon, rng)
        G, done, passi = 0.0, False, 0
        while not done and passi < 1000:
            s2, r, terminated, truncated, _ = env.step(a)
            a2 = epsilon_greedy(Q, s2, epsilon, rng)
            if algoritmo == "q":
                aggiorna_q_learning(Q, s, a, r, s2, terminated, alpha, gamma)
            else:
                aggiorna_sarsa(Q, s, a, r, s2, a2, terminated, alpha, gamma)
            s, a = s2, a2
            G += r
            passi += 1
            done = terminated or truncated
        ritorni.append(G)
    return Q, np.array(ritorni)


def disegna_politica(Q):
    """Stampa la griglia con la freccia greedy in ogni casella e il percorso da S a G."""
    percorso, s = set(), 36
    for _ in range(100):                      # seguo la politica greedy da S
        percorso.add(s)
        if s == 47:
            break
        r, c = divmod(s, 12)
        a = int(np.argmax(Q[s]))
        r = min(max(r + (a == 2) - (a == 0), 0), 3)
        c = min(max(c + (a == 1) - (a == 3), 0), 11)
        s = 36 if (r == 3 and 1 <= c <= 10) else r * 12 + c
    righe = []
    for r in range(4):
        riga = []
        for c in range(12):
            s = r * 12 + c
            if r == 3 and 1 <= c <= 10:
                riga.append("C")
            elif s == 47:
                riga.append("G")
            else:
                f = FRECCE[int(np.argmax(Q[s]))]
                riga.append(f"[{f}]" if s in percorso else f" {f} ")
        righe.append("".join(x if len(x) == 3 else f" {x} " for x in riga))
    return "\n".join(righe)


if __name__ == "__main__":
    n_ripetizioni = 20
    for nome, codice in (("Q-learning", "q"), ("SARSA", "s")):
        tutte = [allena(codice, seed=k) for k in range(n_ripetizioni)]
        medie = np.mean([rit for _, rit in tutte], axis=0)
        print(f"\n=== {nome} ===")
        print(f"ritorno medio durante l'allenamento (ultimi 100 episodi, media su {n_ripetizioni} prove): "
              f"{medie[-100:].mean():.1f}")
        # Una singola prova è "rumorosa" (epsilon resta 0.1, alpha è grande):
        # per vedere la politica tipica usiamo la media delle 20 tabelle Q.
        Q_media = np.mean([Q for Q, _ in tutte], axis=0)
        print("politica greedy imparata (Q media delle prove; tra [ ] il percorso da S a G):")
        print(disegna_politica(Q_media))
    print("\nNota: la strada di Q-learning è più corta (-13), ma mentre esplora ci cade dentro più spesso.")
