"""Test di base del simulatore. Lancia con:  python -m pytest -q"""

import math
import os
import sys

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "examples"))
import racing_sim  # noqa: E402,F401  (registra RacingSim-v0)
from racing_sim import TRACKS, DiscretizeObservation, Discretizer, RacingEnv, Track  # noqa: E402
from racing_sim.sensors import cast_rays  # noqa: E402
from pilota_automatico import autopilot  # noqa: E402


@pytest.mark.parametrize("mode", ["discrete", "continuous"])
def test_gymnasium_api(mode):
    check_env(RacingEnv(action_mode=mode), skip_render_check=True)


def test_gym_make():
    env = gym.make("RacingSim-v0", track="fagiolo", action_mode="continuous")
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)


@pytest.mark.parametrize("name", list(TRACKS))
def test_tracks_are_valid(name):
    t = Track.from_name(name)
    # Il bordo interno non deve incrociarsi: raggio minimo > metà larghezza (con margine).
    assert t.min_radius() > 1.2 * t.half_width
    # Il punto di partenza è sulla linea centrale.
    s, lat, _ = t.project(t.start_pos)
    assert abs(lat) < 1e-6 and (s < 1e-6 or s > t.length - 1e-6)


def test_ray_hits_wall_straight_ahead():
    # Muro verticale a x=10, raggio da (0,0) verso +x: distanza 10.
    a = np.array([[10.0, -5.0]])
    b = np.array([[10.0, 5.0]])
    d = cast_rays((0, 0), 0.0, np.array([0.0, math.pi]), a, b, 50.0)
    assert d[0] == pytest.approx(10.0)
    assert d[1] == pytest.approx(50.0)   # all'indietro non c'è niente


def test_fast_rays_match_full_rays():
    fast = RacingEnv(track="tecnico", action_mode="continuous", fast_rays=True)
    full = RacingEnv(track="tecnico", action_mode="continuous", fast_rays=False)
    o1, _ = fast.reset(seed=0)
    o2, _ = full.reset(seed=0)
    for _ in range(400):
        a = autopilot(fast)
        o1, _, t1, _, _ = fast.step(a)
        o2, _, t2, _, _ = full.step(a)
        np.testing.assert_allclose(o1, o2, atol=1e-6)
        if t1:
            break


def test_driving_off_track_terminates_with_penalty():
    env = RacingEnv(action_mode="discrete")
    env.reset(seed=0)
    for _ in range(500):
        _, r, term, trunc, info = env.step(5)   # gas + sinistra fisso: prima o poi esce
        if term:
            break
    assert term and info["offtrack"] and r < 0


def test_lap_timer_and_lap_completion():
    env = RacingEnv(track="ovale", action_mode="continuous", laps=2)
    env.reset(seed=0)
    laps_seen = 0
    while True:
        _, _, term, trunc, info = env.step(autopilot(env))
        laps_seen += info["lap_completed"]
        if term or trunc:
            break
    assert not info["offtrack"]
    assert info["lap"] == 2 and laps_seen == 2
    assert len(info["lap_times"]) == 2
    assert info["best_lap_time"] == min(info["lap_times"])
    assert sum(info["lap_times"]) == pytest.approx(info["time"])


def test_progress_reward_sums_to_about_one_lap():
    env = RacingEnv(track="ovale", action_mode="continuous")
    env.reset(seed=0)
    rc = env.cfg.reward
    total, steps = 0.0, 0
    while True:
        _, r, term, trunc, info = env.step(autopilot(env))
        total += r
        steps += 1
        if term or trunc:
            break
    expected = rc.progress_per_lap + rc.lap_bonus - rc.time_penalty * steps
    assert total == pytest.approx(expected, abs=2.0)   # piccola differenza: si supera il traguardo


def test_wrong_way_terminates():
    env = RacingEnv(track="ovale", action_mode="continuous")
    env.reset(seed=0)
    env.car.heading += math.pi   # girati al contrario
    for _ in range(400):
        _, _, term, _, info = env.step([0.0, 0.6])
        if term:
            break
    assert term and (info["wrong_way"] or info["offtrack"])


def test_random_start_lap():
    env = RacingEnv(track="fagiolo", action_mode="continuous", random_start=True)
    env.reset(seed=3)
    while True:
        _, _, term, trunc, info = env.step(autopilot(env))
        if term or trunc:
            break
    assert info["lap"] == 1 and not info["offtrack"]


def test_discretizer_roundtrip():
    d = Discretizer([0, 0, -1], [1, 1, 1], [3, [0.2, 0.5], 4])
    assert d.n_states == 3 * 3 * 4
    seen = {d.encode(np.random.default_rng(i).uniform([0, 0, -1], [1, 1, 1])) for i in range(500)}
    assert all(0 <= s < d.n_states for s in seen)
    s = d.encode([0.9, 0.3, -0.9])
    assert d.decode(s) == (2, 1, 0)


def test_discretize_wrapper():
    env = DiscretizeObservation(RacingEnv(n_rays=5, discrete_set="simple"), bins=[3] * 5 + [4, 3])
    assert env.observation_space.n == 3 ** 5 * 4 * 3
    s, _ = env.reset(seed=0)
    assert isinstance(s, int) and env.observation_space.contains(s)
    s, *_ = env.step(0)
    assert env.observation_space.contains(s)


def test_rgb_render():
    pytest.importorskip("pygame")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    env = RacingEnv(render_mode="rgb_array")
    env.reset(seed=0)
    env.step(1)
    frame = env.render()
    assert frame.dtype == np.uint8 and frame.shape == (700, 900, 3)
    env.close()
