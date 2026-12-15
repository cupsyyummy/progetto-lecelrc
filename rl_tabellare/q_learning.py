r"""
Q-learning tabellare, scritto a mano con NumPy.

L'IDEA IN TRE RIGHE
    Q[s, a] = "quanta ricompensa totale (scontata) mi aspetto se nello stato s
               faccio l'azione a e poi guido al meglio".
    Se conosco Q, guidare bene è facile: in ogni stato scelgo argmax_a Q[s, a].
    Q non lo conosco: lo stimo un passo alla volta con l'equazione di Bellman.

L'AGGIORNAMENTO (il cuore di tutto, è una riga sola):

    Q[s,a] <- Q[s,a] + alpha * ( r + gamma * max_a' Q[s',a']  -  Q[s,a] )
                                 \______ bersaglio (target) _/
                                 \______________ errore TD _______________/

  - r + gamma * max Q[s'] è una stima di Q[s,a] "un po' migliore" di quella
    che avevo, perché contiene una ricompensa vera (r) appena osservata;
  - alpha decide quanto mi sposto verso il bersaglio (come il learning rate);
  - il max su a' vuol dire: "da s' in poi supponi che guiderò al MEGLIO",
    anche se in realtà al prossimo passo potrei esplorare (epsilon).
    Per questo Q-learning è "off-policy": impara la politica greedy
    mentre si comporta con quella epsilon-greedy.

Prova:
    python -m rl_tabellare.q_learning                       # ovale, ~2-3 minuti
    python -m rl_tabellare.q_learning --track fagiolo --episodi 5000
"""

from __future__ import annotations

import time

import numpy as np

from .comune import (Risultato, crea_ambiente, epsilon_greedy, epsilon_lineare,
                     riga_di_comando, stampa_progresso, valuta)


def aggiorna_q_learning(Q, s, a, r, s_next, terminale, alpha, gamma):
    """
    Un passo di Q-learning. Modifica Q sul posto e restituisce l'errore TD.

    `terminale` = l'episodio è finito DAVVERO (uscito di pista, giro completato).
    In quel caso non c'è un "dopo": il valore futuro è 0 e il bersaglio è solo r.
    Attenzione: se l'episodio è solo TRONCATO (tempo scaduto) lo stato s' non
    è terminale, l'auto potrebbe continuare: lì il futuro va contato.
    """
    futuro = 0.0 if terminale else np.max(Q[s_next])
    bersaglio = r + gamma * futuro
    errore_td = bersaglio - Q[s, a]
    Q[s, a] += alpha * errore_td
    return errore_td


def allena_q_learning(
    track: str = "ovale",
    n_episodi: int = 3000,
    alpha: float = 0.1,         # passo di apprendimento
    gamma: float = 0.99,        # sconto: quanto conta il futuro (vedi la teoria)
    eps_inizio: float = 1.0,    # all'inizio esploriamo e basta...
    eps_fine: float = 0.02,     # ...alla fine quasi mai
    ripeti: int = 4,            # ogni decisione vale 4 passi del simulatore (0.2 s)
    bins=None,
    valuta_ogni: int = 50,      # ogni quanti episodi facciamo "l'esame" greedy
    seed: int = 0,
    verbose: bool = True,
) -> Risultato:
    rng = np.random.default_rng(seed)
    env = crea_ambiente(track, bins=bins, ripeti=ripeti)
    env_esame = crea_ambiente(track, bins=bins, ripeti=ripeti)   # un ambiente a parte per valutare

    n_stati = env.observation_space.n
    n_azioni = env.action_space.n
    # La tabella: una riga per stato, una colonna per azione. Parte da zero.
    Q = np.zeros((n_stati, n_azioni))

    ris = Risultato("Q-learning", track, Q, parametri=dict(
        n_episodi=n_episodi, alpha=alpha, gamma=gamma, eps_inizio=eps_inizio,
        eps_fine=eps_fine, ripeti=ripeti, seed=seed, bins=bins))
    t0 = time.time()

    for episodio in range(n_episodi):
        epsilon = epsilon_lineare(episodio, n_episodi, eps_inizio, eps_fine)
        s, info = env.reset(seed=int(rng.integers(2**31)))
        G = 0.0
        done = False

        while not done:
            # 1. scelgo l'azione con la politica che ESPLORA
            a = epsilon_greedy(Q, s, epsilon, rng)
            # 2. la eseguo e osservo cosa succede
            s_next, r, terminated, truncated, info = env.step(a)
            # 3. imparo: avvicino Q[s,a] al bersaglio di Bellman (con il max!)
            aggiorna_q_learning(Q, s, a, r, s_next, terminated, alpha, gamma)
            # 4. avanti
            s = s_next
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
    riga_di_comando(allena_q_learning, "qlearning")
