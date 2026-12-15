"""
racing_sim: un piccolo simulatore di corse 2D per imparare il Reinforcement Learning.

    from racing_sim import RacingEnv
    env = RacingEnv(track="ovale", action_mode="discrete")

Oppure con gymnasium.make (dopo `import racing_sim`):
    env = gymnasium.make("RacingSim-v0", track="fagiolo", action_mode="continuous")
"""

from gymnasium.envs.registration import register

from .car import Car, CarParams
from .discretize import DiscretizeObservation, Discretizer
from .env import DISCRETE_ACTIONS, EnvConfig, RacingEnv, RewardConfig
from .track import TRACKS, Track

register(id="RacingSim-v0", entry_point="racing_sim.env:RacingEnv")

__all__ = [
    "Car", "CarParams", "DiscretizeObservation", "Discretizer", "DISCRETE_ACTIONS",
    "EnvConfig", "RacingEnv", "RewardConfig", "TRACKS", "Track",
]
