"""
SARSA tabellare, scritto a mano con NumPy.

Il nome viene dai cinque elementi usati in ogni aggiornamento:
    S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}     ->   S A R S A

L'AGGIORNAMENTO:

    Q[s,a] <- Q[s,a] + alpha * ( r + gamma * Q[s',a']  -  Q[s,a] )

È IDENTICO a Q-learning tranne un punto: al posto di max_a' Q[s',a'] usa
Q[s',a'] dove a' è l'azione che l'agente FARÀ DAVVERO nello stato s'
(scelta con epsilon-greedy, quindi a volte casuale).

Conseguenza: SARSA è "on-policy". Impara il valore della politica che sta
seguendo, esplorazione compresa. Se esplorare vicino al muro è pericoloso
(un'azione a caso e sei fuori), SARSA "lo sa" e impara a stare più lontano
dal bordo. Q-learning invece valuta come se non dovesse mai sbagliare.
Vedi cliff.py per l'esempio classico che mostra la differenza.

Guarda il ciclo qui sotto e confrontalo con q_learning.py: l'unica differenza
di struttura è che l'azione a' va scelta PRIMA di aggiornare, e poi viene
davvero eseguita al passo dopo.

Prova:
    python -m rl_tabellare.sarsa
    python -m rl_tabellare.sarsa --track fagiolo --episodi 5000
"""

from __future__ import annotations

import time

import numpy as np

from .comune import (Risultato, crea_ambiente, epsilon_greedy, epsilon_lineare,
                     riga_di_comando, stampa_progresso, valuta)


def aggiorna_sarsa(Q, s, a, r, s_next, a_next, terminale, alpha, gamma):
    """
    Un passo di SARSA. Modifica Q sul posto e restituisce l'errore TD.
    Unica differenza da aggiorna_q_learning: Q[s_next, a_next] invece di max(Q[s_next]).
    """
    futuro = 0.0 if terminale else Q[s_next, a_next]
    bersaglio = r + gamma * futuro
    errore_td = bersaglio - Q[s, a]
    Q[s, a] += alpha * errore_td
    return errore_td


def allena_sarsa(
    track: str = "ovale",
    n_episodi: int = 3000,
    alpha: float = 0.1,
    gamma: float = 0.99,
    eps_inizio: float = 1.0,
    eps_fine: float = 0.02,
    ripeti: int = 4,
    bins=None,
    valuta_ogni: int = 50,
    seed: int = 0,
    verbose: bool = True,
) -> Risultato:
    rng = np.random.default_rng(seed)
    env = crea_ambiente(track, bins=bins, ripeti=ripeti)
    env_esame = crea_ambiente(track, bins=bins, ripeti=ripeti)

    Q = np.zeros((env.observation_space.n, env.action_space.n))
    ris = Risultato("SARSA", track, Q, parametri=dict(
        n_episodi=n_episodi, alpha=alpha, gamma=gamma, eps_inizio=eps_inizio,
        eps_fine=eps_fine, ripeti=ripeti, seed=seed, bins=bins))
    t0 = time.time()

    for episodio in range(n_episodi):
        epsilon = epsilon_lineare(episodio, n_episodi, eps_inizio, eps_fine)
        s, info = env.reset(seed=int(rng.integers(2**31)))
        a = epsilon_greedy(Q, s, epsilon, rng)   # la prima azione si sceglie prima del ciclo
        G = 0.0
        done = False

        while not done:
            # 1. eseguo l'azione GIÀ scelta e osservo
            s_next, r, terminated, truncated, info = env.step(a)
            # 2. scelgo SUBITO la prossima azione, con la stessa politica che esplora
            a_next = epsilon_greedy(Q, s_next, epsilon, rng)
            # 3. imparo usando proprio quell'azione (non il max!)
            aggiorna_sarsa(Q, s, a, r, s_next, a_next, terminated, alpha, gamma)
            # 4. avanti: a_next sarà davvero l'azione del prossimo passo
            s, a = s_next, a_next
            G += r
            done = terminated or truncated

        ris.ritorni.append(G)
        ris.giri.append(info["lap_times"][0] if info["lap_times"] else None)
        ris.epsilon.append(epsilon)

        if (episodio + 1) % valuta_ogni == 0 or episodio == n_episodi - 1:
            esame = valuta(env_esame, Q)
            ris.valutazioni.append((episodio + 1, esame["ritorno"], esame["giro"], esame["progresso"]))
            if verbose and (episodio + 1) % (valuta_ogni * 10) == 0:
                stampa_progresso(ris, episodio + 1, epsilon, esame, time.time() - t0)

    return ris


if __name__ == "__main__":
    riga_di_comando(allena_sarsa, "sarsa")
