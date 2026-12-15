# Progetto RL: il giro più veloce

Un piccolo simulatore di corse 2D (vista dall'alto) per imparare il
Reinforcement Learning: un agente deve imparare a fare il giro più veloce
possibile su un circuito.

Gira su CPU, senza GPU, anche senza grafica (circa 10.000 passi al secondo,
cioè ~8 minuti di guida simulata per ogni secondo reale).

![piste](docs/piste.png)

## Installazione

```bash
python -m venv .venv
source .venv/bin/activate          # su Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # verifica che tutto funzioni
```

## Prova a guidare tu

```bash
python -m racing_sim.play                        # pista "ovale"
python -m racing_sim.play --track tecnico --laps 3
```

Frecce SU/GIU = gas/freno, SINISTRA/DESTRA = sterzo, R = ricomincia, ESC = esci.

Per avere un tempo di riferimento da battere c'è un pilota automatico scritto
a mano (non è RL, conosce la geometria della pista):

```bash
python examples/pilota_automatico.py              # tempi su tutte le piste
python examples/pilota_automatico.py --track fagiolo --render
```

| pista   | lunghezza | giro del pilota automatico |
|---------|-----------|----------------------------|
| ovale   | 284 m     | ~20.9 s                    |
| fagiolo | 365 m     | ~23.1 s                    |
| tecnico | 477 m     | ~31.5 s                    |

## Uso dall'RL

```python
from racing_sim import RacingEnv

env = RacingEnv(track="ovale", action_mode="discrete")   # oppure "continuous"
obs, info = env.reset(seed=0)
done = False
while not done:
    action = env.action_space.sample()                   # qui ci andrà il tuo agente
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(info["lap_times"], info["best_lap_time"])
```

Funziona anche con `gymnasium.make("RacingSim-v0", track="fagiolo")` dopo
`import racing_sim`. Per vedere la finestra aggiungi `render_mode="human"`;
con `render_mode="rgb_array"` `env.render()` restituisce un'immagine (per i video).

### Osservazione

Un vettore di `n_rays + 2` numeri, già normalizzati:

| indice         | significato                                                    | intervallo |
|----------------|----------------------------------------------------------------|------------|
| `0 … n_rays-1` | distanza dal bordo per ogni raggio (da -90° a +90°) / 60 m      | 0 … 1      |
| `n_rays`       | velocità / velocità massima                                    | 0 … 1      |
| `n_rays + 1`   | angolo tra muso dell'auto e direzione della pista / π          | -1 … 1     |

`env.obs_names` ti dà i nomi delle componenti.

### Azioni

- **discrete** (Q-learning, SARSA, DQN): `discrete_set="full"` ha 9 azioni
  (niente, gas, freno, sinistra, destra e le combinazioni), `"simple"` ne ha 5
  (gas, sinistra, destra, freno, niente). Le tabelle sono in `DISCRETE_ACTIONS`
  in `racing_sim/env.py`.
- **continuous** (REINFORCE, PPO): `[sterzo, gas_freno]`, entrambi in [-1, 1].
  Sterzo +1 = sinistra; gas_freno > 0 è gas, < 0 è freno.

### Ricompensa

Per ogni passo (20 passi = 1 secondo):

- `+` progresso lungo la pista (un giro completo vale 100 in totale)
- `-` 0.05 di penalità per il tempo (quindi -1 al secondo: conviene andare veloci)
- `-` 20 se esci di pista (e l'episodio finisce)
- `+` 50 quando completi un giro

Tutti i pesi sono in `RewardConfig`; c'è anche un bonus opzionale per i checkpoint:

```python
from racing_sim import RacingEnv, RewardConfig
env = RacingEnv(reward=RewardConfig(time_penalty=0.1, checkpoint_bonus=2.0))
```

L'episodio termina (`terminated`) se esci di pista, se vai contromano per più
di 15 m o se completi `laps` giri; viene troncato (`truncated`) dopo `max_steps` passi.

### Cronometro

In `info` trovi: `lap_time` (giro in corso), `last_lap_time`, `best_lap_time`
(resta tra un reset e l'altro), `lap_times`, `lap`, `progress_frac`, `speed`.
Nota: il primo giro parte da fermo, quindi è sempre un po' più lento.

### Discretizzare per l'RL tabellare

```python
from racing_sim import RacingEnv, DiscretizeObservation
import numpy as np

env = RacingEnv(n_rays=5, discrete_set="simple")
# 5 raggi con 3 secchielli, velocità con 4, angolo con 3:
env = DiscretizeObservation(env, bins=[3, 3, 3, 3, 3, 4, 3])
Q = np.zeros((env.observation_space.n, env.action_space.n))   # 2916 x 5
state, info = env.reset(seed=0)                                # state è un intero
```

Al posto di un numero di secchielli puoi passare le soglie a mano, ad esempio
`[0.1, 0.25, 0.5]` per un raggio (4 secchielli, più fini vicino al muro).
`env.discretizer.decode(state)` ti dice a quali secchielli corrisponde uno stato.

### Tutte le opzioni

Le trovi in `EnvConfig` (`racing_sim/env.py`): pista, numero e ampiezza dei
raggi, durata del passo, giri, partenza casuale (`random_start=True`, utile
per esplorare tutta la pista), parametri fisici dell'auto (`CarParams`).

## Passo 2: Q-learning e SARSA a mano

Teoria, guida alla lettura del codice ed esercizi in
[docs/passo2_rl_tabellare.md](docs/passo2_rl_tabellare.md).

```bash
python -m rl_tabellare.cliff         # riscaldamento: la differenza tra i due algoritmi
python -m rl_tabellare.confronto     # allena entrambi sull'ovale (~5 min), grafico + pilota automatico
python -m rl_tabellare.guarda risultati/qlearning_ovale.npz
```

## Com'è fatto

| file                         | cosa contiene                                               |
|------------------------------|-------------------------------------------------------------|
| `racing_sim/track.py`        | piste: linea centrale, bordi, checkpoint, progresso         |
| `racing_sim/car.py`          | fisica dell'auto (modello a bicicletta con aderenza)        |
| `racing_sim/sensors.py`      | sensori a raggi, vettorizzati con NumPy                     |
| `racing_sim/env.py`          | l'ambiente Gymnasium: azioni, osservazioni, ricompensa      |
| `racing_sim/discretize.py`   | discretizzazione per Q-learning e SARSA                     |
| `racing_sim/render.py`       | grafica con pygame                                          |
| `racing_sim/play.py`         | guida da tastiera                                           |
| `examples/`                  | pilota automatico di riferimento e benchmark di velocità    |
| `rl_tabellare/`              | passo 2: Q-learning e SARSA scritti a mano con NumPy        |

La fisica è semplice ma ha un punto importante: l'aderenza è limitata, quindi
se entri in curva troppo veloce l'auto allarga e finisce fuori. Per fare il
giro più veloce l'agente deve imparare a frenare prima delle curve.

Per aggiungere una pista basta una lista di punti in `TRACKS` (`track.py`);
il test `test_tracks_are_valid` controlla che le curve non siano troppo strette.
