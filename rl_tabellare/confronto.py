"""
Allena Q-learning e SARSA sulla stessa pista, disegna le curve di
apprendimento e confronta i tempi con il pilota automatico.

    python -m rl_tabellare.confronto                         # ovale, ~5 minuti
    python -m rl_tabellare.confronto --track fagiolo --episodi 5000

Il grafico va in risultati/confronto_<pista>.png. Tre pannelli:
  1. ritorno per episodio durante l'allenamento (media mobile): sale quando
     l'agente impara; è "sporcato" dall'esplorazione;
  2. tempo sul giro nell'esame greedy (epsilon = 0) ogni 50 episodi, con la
     linea del pilota automatico: è la misura che ci interessa davvero;
  3. epsilon: per leggere le altre due curve tenendo conto di quanto si esplorava.

Confronto onesto: l'agente parte da fermo e fa 1 giro, quindi lo confrontiamo
con il PRIMO giro del pilota automatico (anche lui da fermo), non con il suo
giro lanciato.
"""

from __future__ import annotations

import argparse
import importlib.util
import os

import numpy as np

from racing_sim import RacingEnv

from .q_learning import allena_q_learning
from .sarsa import allena_sarsa


def giro_pilota_automatico(track: str) -> float:
    """Primo giro (da fermo) del pilota automatico scritto a mano in examples/."""
    percorso = os.path.join(os.path.dirname(__file__), "..", "examples", "pilota_automatico.py")
    spec = importlib.util.spec_from_file_location("pilota_automatico", percorso)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    env = RacingEnv(track=track, action_mode="continuous", laps=1)
    env.reset(seed=0)
    while True:
        _, _, terminated, truncated, info = env.step(modulo.autopilot(env))
        if terminated or truncated:
            return info["lap_times"][0] if info["lap_times"] else float("nan")


def media_mobile(x, n=100):
    x = np.asarray(x, dtype=float)
    if len(x) < n:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    return np.concatenate([np.full(n - 1, np.nan), (c[n:] - c[:-n]) / n])


def disegna(risultati, giro_auto, track, percorso):
    import matplotlib
    matplotlib.use("Agg")                    # niente finestra: salviamo solo il file
    import matplotlib.pyplot as plt

    colori = {"Q-learning": "#2a6fdb", "SARSA": "#e8743b"}
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True,
                           gridspec_kw={"height_ratios": [3, 3, 1.2]})
    for ris in risultati:
        c = colori.get(ris.algoritmo)
        ax[0].plot(media_mobile(ris.ritorni), color=c, label=ris.algoritmo)
        ep = [v[0] for v in ris.valutazioni]
        giri = [np.nan if v[2] is None else v[2] for v in ris.valutazioni]
        ax[1].plot(ep, giri, "o-", ms=3, color=c, label=ris.algoritmo)
        ax[2].plot(ris.epsilon, color=c)
    ax[1].axhline(giro_auto, color="#555", ls="--", label=f"pilota automatico ({giro_auto:.2f} s)")

    ax[0].set_ylabel("ritorno (media su 100 ep.)")
    ax[0].set_title(f"Pista '{track}': curve di apprendimento")
    ax[1].set_ylabel("giro nell'esame greedy (s)\n(buchi = giro non finito)")
    ax[2].set_ylabel("epsilon")
    ax[2].set_xlabel("episodio")
    for a in ax[:2]:
        a.legend(frameon=False)
    for a in ax:
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(percorso) or ".", exist_ok=True)
    fig.savefig(percorso, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", default="ovale")
    ap.add_argument("--episodi", type=int, default=3000)
    ap.add_argument("--ripeti", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    giro_auto = giro_pilota_automatico(args.track)
    print(f"Pilota automatico, primo giro da fermo: {giro_auto:.2f} s\n")

    risultati = []
    for allena, nome in ((allena_q_learning, "qlearning"), (allena_sarsa, "sarsa")):
        ris = allena(track=args.track, n_episodi=args.episodi, ripeti=args.ripeti, seed=args.seed)
        ris.salva(f"risultati/{nome}_{args.track}.npz")
        risultati.append(ris)
        print()

    grafico = f"risultati/confronto_{args.track}.png"
    disegna(risultati, giro_auto, args.track, grafico)

    print(f"{'':12s} {'esame finale':>14s} {'miglior esame':>14s} {'giri completati':>16s}")
    print(f"{'':12s} {'':>14s} {'':>14s} {'(ultimi 500 ep.)':>16s}")
    for ris in risultati:
        finale = ris.valutazioni[-1][2]
        migliore = ris.miglior_giro_greedy()
        ultimi = ris.giri[-500:]
        quota = sum(g is not None for g in ultimi) / len(ultimi)
        print(f"{ris.algoritmo:12s} {f'{finale:.2f} s' if finale else 'non finito':>14s} "
              f"{f'{migliore:.2f} s' if migliore else '-':>14s} {quota:>16.0%}")
    print(f"{'pilota auto':12s} {f'{giro_auto:.2f} s':>14s}")
    print(f"\nGrafico salvato in {grafico}")
