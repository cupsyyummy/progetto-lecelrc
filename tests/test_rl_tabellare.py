"""Test del passo 2 (Q-learning e SARSA). Veloci: niente allenamenti lunghi."""

import numpy as np
import pytest

from rl_tabellare.comune import RipetiAzione, crea_ambiente, epsilon_greedy, epsilon_lineare, greedy
from rl_tabellare.q_learning import aggiorna_q_learning, allena_q_learning
from rl_tabellare.sarsa import aggiorna_sarsa, allena_sarsa


def test_aggiornamento_q_learning_a_mano():
    # Lo stesso esempio della teoria (docs/passo2_rl_tabellare.md).
    Q = np.zeros((2, 3))
    Q[0, 1] = 2.0
    Q[1] = [4.0, 10.0, 6.0]
    errore = aggiorna_q_learning(Q, s=0, a=1, r=1.0, s_next=1, terminale=False, alpha=0.5, gamma=0.9)
    # bersaglio = 1 + 0.9 * max(4, 10, 6) = 10 ; errore = 10 - 2 = 8 ; Q = 2 + 0.5 * 8 = 6
    assert errore == pytest.approx(8.0)
    assert Q[0, 1] == pytest.approx(6.0)


def test_aggiornamento_sarsa_a_mano():
    Q = np.zeros((2, 3))
    Q[0, 1] = 2.0
    Q[1] = [4.0, 10.0, 6.0]
    # SARSA usa l'azione davvero scelta (a' = 0, magari per esplorazione), non il max
    errore = aggiorna_sarsa(Q, s=0, a=1, r=1.0, s_next=1, a_next=0, terminale=False, alpha=0.5, gamma=0.9)
    # bersaglio = 1 + 0.9 * 4 = 4.6 ; errore = 2.6 ; Q = 2 + 1.3 = 3.3
    assert errore == pytest.approx(2.6)
    assert Q[0, 1] == pytest.approx(3.3)


def test_stato_terminale_non_ha_futuro():
    Q = np.full((2, 2), 100.0)
    aggiorna_q_learning(Q, 0, 0, r=-20.0, s_next=1, terminale=True, alpha=1.0, gamma=0.99)
    aggiorna_sarsa(Q, 0, 1, r=-20.0, s_next=1, a_next=0, terminale=True, alpha=1.0, gamma=0.99)
    assert Q[0, 0] == -20.0 and Q[0, 1] == -20.0


def test_epsilon_greedy():
    rng = np.random.default_rng(0)
    Q = np.array([[0.0, 5.0, 1.0]])
    assert all(epsilon_greedy(Q, 0, 0.0, rng) == 1 for _ in range(50))
    azioni = [epsilon_greedy(Q, 0, 1.0, rng) for _ in range(300)]
    assert set(azioni) == {0, 1, 2}
    # a pari merito si sceglie a caso, non sempre la prima
    assert {greedy(np.zeros((1, 3)), 0, rng) for _ in range(100)} == {0, 1, 2}


def test_epsilon_lineare():
    assert epsilon_lineare(0, 100) == pytest.approx(1.0)
    assert epsilon_lineare(70, 100) == pytest.approx(0.02)
    assert epsilon_lineare(99, 100) == pytest.approx(0.02)
    assert 0.02 < epsilon_lineare(35, 100) < 1.0


def test_ambiente_discreto_e_ripeti_azione():
    env = crea_ambiente("ovale", ripeti=4)
    assert isinstance(env, RipetiAzione)
    assert env.observation_space.n == 8640 and env.action_space.n == 5
    s, _ = env.reset(seed=0)
    assert 0 <= s < env.observation_space.n
    env.step(0)
    assert env.unwrapped.steps == 4      # un passo dell'agente = 4 passi del simulatore


@pytest.mark.parametrize("allena", [allena_q_learning, allena_sarsa])
def test_allenamento_breve(allena):
    ris = allena(n_episodi=30, valuta_ogni=10, verbose=False)
    assert len(ris.ritorni) == 30 and len(ris.valutazioni) == 3
    assert np.any(ris.Q != 0)            # ha imparato qualcosa
