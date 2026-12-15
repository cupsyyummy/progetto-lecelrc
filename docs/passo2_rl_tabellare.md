# Passo 2: RL tabellare a mano (Q-learning e SARSA)

Obiettivo di questo passo: capire *da dentro* i due algoritmi classici
dell'RL, scrivendoli con solo NumPy, e vederli imparare a guidare.
Tutto gira su CPU in pochi minuti.

Il codice è in [`rl_tabellare/`](../rl_tabellare). Ogni file è commentato e si
legge dall'alto in basso; l'algoritmo vero e proprio sta in poche righe.

## Come organizzare il tempo (~2 settimane da 7-8 ore)

| quando        | cosa                                                                    | tempo  |
|---------------|-------------------------------------------------------------------------|--------|
| settimana 1   | teoria §1-§5 di questo file                                             | ~2 h   |
|               | `cliff.py` + esercizi 1 e 2                                             | ~1.5 h |
|               | leggere `comune.py` e `q_learning.py`, primo allenamento, esercizi 3 e 4 | ~3 h   |
| settimana 2   | teoria §6-§8, `sarsa.py`, `confronto.py`                                 | ~2 h   |
|               | esercizi 5, 6 e 7                                                       | ~4 h   |
|               | esercizio 8 (sfida libera), se ti va                                     | ~2+ h  |

## Avvio rapido

```bash
pip install -r requirements.txt            # aggiunge matplotlib per i grafici
python -m rl_tabellare.cliff               # riscaldamento, 10 secondi
python -m rl_tabellare.q_learning          # Q-learning sull'ovale, ~2-3 minuti
python -m rl_tabellare.sarsa               # SARSA sull'ovale, ~2 minuti
python -m rl_tabellare.confronto           # entrambi + grafico + pilota automatico, ~5 minuti
python -m rl_tabellare.guarda risultati/qlearning_ovale.npz           # guardalo guidare
python -m rl_tabellare.guarda risultati/qlearning_ovale.npz --tabella 15   # cosa ha imparato
```

---

## 1. Il problema: un agente, un ambiente, un ciclo

A ogni passo *t*:

1. l'agente vede lo **stato** `s_t`;
2. sceglie un'**azione** `a_t`;
3. l'ambiente risponde con una **ricompensa** `r_{t+1}` e un nuovo stato `s_{t+1}`.

Nel nostro caso:

| concetto   | nel simulatore                                                                 |
|------------|--------------------------------------------------------------------------------|
| stato      | 5 raggi + velocità + angolo con la pista, divisi in secchielli → un intero tra 0 e 8639 |
| azione     | una di 5: gas, sinistra, destra, freno, niente                                  |
| ricompensa | + progresso lungo la pista, −0.05 per passo, −20 se esci, +50 al traguardo      |
| episodio   | dalla partenza fino al traguardo, all'uscita di pista o al tempo scaduto        |

Una **politica** π dice cosa fare in ogni stato. È ciò che vogliamo imparare.

L'obiettivo non è la ricompensa del singolo passo ma il **ritorno**, la somma
di tutte le ricompense future, scontate:

```
G_t = r_{t+1} + γ·r_{t+2} + γ²·r_{t+3} + ...
```

Questa formulazione (stati, azioni, ricompense, transizioni che dipendono solo
dallo stato attuale) si chiama **processo decisionale di Markov (MDP)**.

> **Attenzione, onestamente:** il nostro stato discreto *non* è davvero di
> Markov. Due posizioni diverse in pista possono cadere negli stessi
> secchielli, e la cosa giusta da fare lì può essere diversa. È uno dei limiti
> dell'approccio tabellare e uno dei motivi per cui l'agente non diventa perfetto.

## 2. Lo sconto γ (gamma)

γ è tra 0 e 1. Una ricompensa che arriva tra *k* passi vale γ^k volte una che
arriva adesso. Due modi di vederlo:

- **orizzonte**: l'agente "vede" circa `1 / (1 − γ)` passi nel futuro.
  Con γ = 0.99 sono ~100 decisioni. Nel nostro codice una decisione dura
  0.2 s (azione ripetuta 4 volte), quindi l'agente guarda ~20 s avanti:
  abbastanza per capire che frenare *ora* evita di uscire *dopo*.
- **matematica**: con γ < 1 la somma è sempre finita.

Con γ = 0.9 l'orizzonte scende a ~10 decisioni = 2 secondi. Basta per
evitare il muro? È l'esercizio 3.

## 3. La funzione valore Q

```
Q^π(s, a) = ritorno medio se nello stato s faccio a, e poi seguo π
```

Se conoscessimo la Q della politica *ottima*, `Q*`, guidare bene sarebbe banale:

```
in ogni stato:  a = argmax_a Q*(s, a)          (politica "greedy")
```

Nell'RL tabellare Q è letteralmente una tabella NumPy:
`Q = np.zeros((n_stati, n_azioni))`, cioè 8640 × 5 numeri.

## 4. L'equazione di Bellman

L'idea chiave: il valore di oggi = ricompensa di oggi + valore (scontato) di domani.

Per la politica ottima:

```
Q*(s, a) = E[ r + γ · max_a' Q*(s', a') ]
```

"Faccio *a*, prendo *r*, arrivo in *s'*, e da lì in poi faccio il meglio".
È una definizione *ricorsiva*: Q compare a sinistra e a destra.

Per una politica qualsiasi π (servirà per SARSA):

```
Q^π(s, a) = E[ r + γ · Q^π(s', a') ]      con a' scelta da π
```

## 5. Dall'equazione all'algoritmo: il TD learning

Non conosciamo le probabilità di transizione, quindi non possiamo calcolare
quella media E[...]. Però guidando *osserviamo* dei campioni (s, a, r, s').
Ognuno dà una stima rumorosa del lato destro, il **bersaglio** (target):

```
bersaglio = r + γ · max_a' Q(s', a')
```

E spostiamo Q(s, a) di un pezzetto verso il bersaglio:

```
Q(s, a) ← Q(s, a) + α · (bersaglio − Q(s, a))
                         \_______ errore TD ______/
```

Questo è **Q-learning** ([`q_learning.py`](../rl_tabellare/q_learning.py),
funzione `aggiorna_q_learning`). Se sai la discesa del gradiente lo riconosci:
α è il learning rate, l'errore TD è come (y − ŷ). La differenza è che il
"vero valore" y non lo conosciamo: usiamo la nostra stessa stima di domani.
Si chiama *bootstrapping* ed è il cuore del TD (Temporal Difference) learning.

**Esempio numerico** (lo trovi anche in `tests/test_rl_tabellare.py`):
Q(s, a) = 2, r = 1, γ = 0.9, α = 0.5, e nello stato s' Q vale [4, 10, 6].

```
bersaglio  = 1 + 0.9 · max(4, 10, 6) = 1 + 9 = 10
errore TD  = 10 − 2 = 8
nuovo Q    = 2 + 0.5 · 8 = 6
```

**Stati terminali.** Se l'episodio *finisce davvero* (uscito di pista,
traguardo) non c'è un domani: il bersaglio è solo `r`. Se invece viene solo
*troncato* perché è scaduto il tempo, lo stato non è terminale (l'auto
potrebbe continuare) e il futuro va contato. È per questo che Gymnasium
distingue `terminated` da `truncated`: nel codice passiamo solo `terminated`.

## 6. Esplorazione: ε-greedy

Se l'agente sceglie sempre l'azione migliore *secondo la sua stima attuale*,
non prova mai le altre e non scopre se sono migliori. Serve esplorare.

```
con probabilità ε:   azione a caso        (esplorazione)
altrimenti:          argmax_a Q(s, a)     (sfruttamento)
```

Nel codice ε scende da 1.0 a 0.02 nel primo 70% degli episodi
(`epsilon_lineare` in [`comune.py`](../rl_tabellare/comune.py)): all'inizio
l'agente non sa niente e prova di tutto, alla fine guida quasi sempre al meglio.

Un dettaglio che conta: all'inizio Q è tutta zero, tutte le azioni sono a pari
merito. `np.argmax` sceglierebbe sempre la prima (gas!). Per questo `greedy()`
sceglie a caso tra le azioni a pari merito.

Per misurare quanto ha imparato l'agente facciamo ogni 50 episodi un "esame"
con ε = 0 (`valuta()`): durante l'allenamento i tempi sono peggiori di quello
che l'agente sa fare, perché ogni tanto fa apposta una cosa a caso.

## 7. SARSA e la differenza con Q-learning

SARSA ([`sarsa.py`](../rl_tabellare/sarsa.py)) cambia una sola cosa nel bersaglio:

```
Q-learning:  bersaglio = r + γ · max_a' Q(s', a')     ← l'azione migliore
SARSA:       bersaglio = r + γ · Q(s', a')            ← l'azione che farò davvero
```

dove *a'* è scelta con ε-greedy, quindi a volte è casuale. Per questo nel
ciclo di SARSA l'azione successiva si sceglie *prima* dell'aggiornamento e poi
si esegue davvero.

|                       | Q-learning                         | SARSA                                     |
|-----------------------|------------------------------------|-------------------------------------------|
| tipo                  | **off-policy**: impara la politica greedy mentre ne segue un'altra | **on-policy**: impara la politica che sta seguendo |
| cosa stima            | Q\* (guida perfetta da domani)     | Q della politica ε-greedy (con i suoi errori) |
| vicino al pericolo    | ottimista: "da domani non sbaglio" | prudente: "potrei fare una mossa a caso"  |
| quando ε → 0          | uguali                             | uguali                                    |

L'esempio classico è [`cliff.py`](../rl_tabellare/cliff.py): Q-learning
impara la strada rasente al precipizio, SARSA quella sicura. In pista il
precipizio è il muro: aspettati che SARSA stia un po' più lontano dai bordi
mentre esplora.

## 8. Leggere le curve e i limiti del tabellare

`python -m rl_tabellare.confronto` produce `risultati/confronto_<pista>.png`:

![curve di apprendimento sull'ovale](confronto_ovale.png)

- **Ritorno durante l'allenamento**: all'inizio è intorno a −20 (si esce di
  pista subito), poi sale sopra 100 quando l'agente finisce il giro. È
  "sporcato" dall'esplorazione.
- **Esame greedy**: il tempo sul giro con ε = 0. I buchi sono esami in cui
  l'agente non ha finito il giro. La linea tratteggiata è il pilota automatico.
- **ε**: aiuta a capire le altre due. Quasi tutto l'apprendimento "visibile"
  avviene quando ε scende sotto 0.3: prima l'agente si schianta troppo
  spesso per arrivare lontano.

Risultati che ho ottenuto io (seed 0, impostazioni di default):

| pista (episodi)  | Q-learning: esame finale / migliore | SARSA: esame finale / migliore | pilota automatico (1° giro da fermo) |
|------------------|-------------------------------------|--------------------------------|--------------------------------------|
| ovale (3000)     | 26.65 s / 24.60 s                   | 24.05 s / 23.60 s              | 22.35 s                              |
| fagiolo (5000)   | 35.05 s / 31.45 s                   | 28.45 s / **22.05 s**          | 24.60 s                              |
| tecnico (6000)   | 43.35 s / 35.60 s                   | non finito / 33.70 s           | 33.25 s                              |

Ogni allenamento dura 1.5-4 minuti su CPU.

Tre cose da notare. Primo: l'esame *finale* è quasi sempre peggiore del
*migliore*. La politica greedy salta da un esame all'altro, perché basta che
un valore Q superi di poco un altro per cambiare azione in uno stato (guarda
il pannello centrale: è tutt'altro che una curva liscia). Secondo: su
`fagiolo` SARSA, in un esame, ha battuto il pilota automatico (22.05 s
contro 24.60 s), ma non è riuscito a tenere quella politica. Terzo: in
media il pilota automatico, che conosce la geometria della pista, resta più
veloce. Ecco cosa limita l'approccio tabellare.

- **Esplosione degli stati**: 7 componenti con 3-5 secchielli = 8640 stati.
  Un secchiello in più per ogni raggio li moltiplica per ~5. Più stati =
  serve molta più esperienza per visitarli tutti.
- **Nessuna generalizzazione**: l'agente visita solo ~400 degli 8640 stati, e
  quello che impara in uno stato non dice niente agli stati vicini. "Muro a
  9.1 m" e "muro a 8.9 m" sono due righe diverse della tabella, senza legame.
- **Secchielli grossolani**: dentro lo stesso secchiello la velocità può
  variare di 7 m/s. L'agente non può essere preciso con la frenata.

Il passo 3 risolve proprio questi problemi: al posto della tabella una rete
neurale che prende i numeri reali e generalizza (DQN). L'aggiornamento di
Bellman resterà *lo stesso*: cambia solo chi tiene in memoria Q.

---

## Esercizi

Per ognuno: prima **prevedi** cosa succederà e scrivilo, poi prova. È lì che si impara.

**1. Bellman a mano** (carta e penna, 15 min).
Q(s, ·) = [0, 3, 1], Q(s', ·) = [5, −2, 8], r = −1, γ = 0.9, α = 0.1, a = 1.
Calcola il nuovo Q(s, 1) con Q-learning e con SARSA se a' = 1. Poi controlla
con `aggiorna_q_learning` e `aggiorna_sarsa`. Cosa cambia se s' è terminale?

**2. Il precipizio** (`cliff.py`, 30 min).
Prova ε = 0.01 e ε = 0.3 (parametro `epsilon` di `allena`). Come cambiano le
due strade e i ritorni medi? Perché con ε piccolo i due algoritmi si
assomigliano? Che strada sceglierebbe SARSA se ε scendesse a 0 col tempo?

**3. Lo sconto** (45 min).
Allena Q-learning sull'ovale con `--gamma 0.9` e `--gamma 0.999`. Con 0.9
l'orizzonte è ~2 s. Riesce a imparare a frenare? E con 0.999 impara più
lentamente? Perché?

**4. Quanto spesso decidere** (45 min).
Prova `--ripeti 1`, `2`, `8`. Con 1 un giro sono ~450 decisioni, con 8 ~55.
Cosa succede alla velocità di apprendimento e al tempo finale? (Indizio: con 2
io ho ottenuto un giro migliore che con 4 sull'ovale, ma ci ha messo di più a
cominciare.)

**5. Progettare lo stato** (1-1.5 h).
`BINS_DEFAULT` in `comune.py` decide cosa "vede" l'agente.
(a) Togli l'angolo (una sola soglia lontanissima, es. `[2.0]`, lo rende un
solo secchiello). Peggiora? (b) Dai alla velocità 8 secchielli invece di 5.
Quanti stati diventano? Quanti ne visita l'agente
(`guarda.py --tabella 1` lo stampa)? (c) Prova a inventare la tua
discretizzazione: qual è la più piccola che riesce ancora a fare il giro?

**6. Expected SARSA** (1 h).
Scrivi `aggiorna_expected_sarsa`: al posto di Q(s', a') usa la *media* di
Q(s', ·) pesata con le probabilità della politica ε-greedy:
`(1 − ε) · max Q(s') + ε · media(Q(s'))`. Prima di scriverla, dimostra perché
è così (quanto vale la probabilità dell'azione migliore?) e chiediti cosa
succede quando due azioni sono a pari merito. Aggiungi un test con un esempio fatto a mano come in
`tests/test_rl_tabellare.py`. Dove si piazza rispetto agli altri due?

**7. Inizializzazione ottimista** (1 h).
Invece di `np.zeros`, parti con `Q = np.full(..., 50.0)` e ε fisso molto
basso (0.01). Ogni azione non provata sembra fantastica, quindi l'agente la
prova: è un altro modo di esplorare. Funziona? Più o meno in fretta di ε-greedy?

**8. Sfida: battere il pilota automatico** (libero).
Su `fagiolo` e `tecnico` il tabellare è ancora lontano. Idee da combinare:
più episodi; `random_start=True` in `crea_ambiente` (parte da punti a caso,
così vede tutta la pista); α che scende col tempo; un bonus ai checkpoint
(`reward=RewardConfig(checkpoint_bonus=2.0)`); Double Q-learning (due tabelle,
per correggere l'ottimismo del max). Poi prova anche la generalizzazione:
`python -m rl_tabellare.guarda risultati/qlearning_ovale.npz --track fagiolo`.
La tabella imparata sull'ovale sa guidare su un'altra pista? Perché?

**9. Tenere la politica migliore** (30 min).
Visto che l'esame finale è spesso peggiore del migliore, modifica il ciclo
di allenamento per salvare una copia di Q (`Q.copy()`) ogni volta che
l'esame greedy fa il miglior tempo finora. È "barare"? Pensa alla
differenza tra un esame su una pista deterministica (sempre uguale) e uno su
una pista con partenza casuale.

Se ti blocchi su un esercizio, chiedi pure: le soluzioni le vediamo insieme.

## Per approfondire

Sutton e Barto, *Reinforcement Learning: An Introduction* (2ª edizione,
gratis online): capitolo 3 (MDP e Bellman), capitolo 6 (TD learning,
Q-learning, SARSA, esempio del precipizio). È il riferimento per tutto il resto del progetto.
