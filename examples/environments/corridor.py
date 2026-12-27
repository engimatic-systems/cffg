"""A noisy corridor environment for the discrete agent example."""

import numpy as np

from cffg.models.gridworld import LEFT, RIGHT, STAY, observation_matrix


class CorridorEnv:
    """Ground truth: deterministic motion, noisy observation of position."""

    def __init__(self, k: int = 6, acc: float = 0.9, start: int = 0, seed: int = 0):
        self.k, self.acc, self.pos = k, acc, start
        self.a = observation_matrix(k, acc)
        self.rng = np.random.default_rng(seed)

    def step(self, action: int) -> int:
        self.pos = {LEFT: max(self.pos - 1, 0), STAY: self.pos, RIGHT: min(self.pos + 1, self.k - 1)}[action]
        return int(self.rng.choice(self.k, p=self.a[:, self.pos]))
