"""
Guarda guidare una tabella Q salvata, e sbircia dentro la tabella.

    python -m rl_tabellare.guarda risultati/qlearning_ovale.npz
    python -m rl_tabellare.guarda risultati/sarsa_ovale.npz --tabella 15   # senza finestra

Con --tabella N stampa gli N stati più "sicuri" (dove la differenza tra
l'azione migliore e la seconda è più grande), tradotti in parole: è il modo
per capire COSA ha imparato l'agente, regola per regola.
"""

from __future__ import annotations

import argparse

import numpy as np

from .comune import BINS_DEFAULT, carica, crea_ambiente, greedy

NOMI_AZIONI = ["gas", "sinistra", "destra", "freno", "niente"]   # DISCRETE_ACTIONS["simple"]
NOMI_COMPONENTI = ["dx 90°", "dx 45°", "davanti", "sx 45°", "sx 90°", "velocità", "angolo"]


def stampa_tabella(Q, env, n):
    discretizer = env.get_wrapper_attr("discretizer")
    visitati = np.flatnonzero((Q != 0).any(axis=1))
    ordinati = np.sort(Q[visitati], axis=1)
    margine = ordinati[:, -1] - ordinati[:, -2]
    print(f"Stati visitati: {len(visitati)} su {Q.shape[0]}\n")
    print("secchielli per componente (0 = valore più basso)  ->  azione migliore   [Q di ogni azione]")
    for i in np.argsort(-margine)[:n]:
        s = visitati[i]
        secchielli = discretizer.decode(int(s))
        descr = " ".join(f"{nome}={b}" for nome, b in zip(NOMI_COMPONENTI, secchielli))
        valori = " ".join(f"{v:6.1f}" for v in Q[s])
        print(f"{descr}  ->  {NOMI_AZIONI[int(np.argmax(Q[s]))]:9s} [{valori}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--tabella", type=int, default=0, help="stampa N stati invece di aprire la finestra")
    ap.add_argument("--track", default=None, help="prova la tabella su un'altra pista")
    args = ap.parse_args()

    Q, meta = carica(args.file)
    track = args.track or meta["track"]
    bins = meta.get("bins") or BINS_DEFAULT
    if args.tabella:
        stampa_tabella(Q, crea_ambiente(track, bins=bins, ripeti=meta["ripeti"]), args.tabella)
    else:
        env = crea_ambiente(track, bins=bins, ripeti=meta["ripeti"], render_mode="human")
        rng = np.random.default_rng(0)
        s, info = env.reset(seed=0)
        done = False
        while not done:
            s, r, terminated, truncated, info = env.step(greedy(Q, s, rng))
            done = terminated or truncated
        esito = f"giro in {info['lap_times'][0]:.2f} s" if info["lap_times"] else "fuori pista"
        print(f"{meta['algoritmo']} su '{track}': {esito}")
        env.close()
