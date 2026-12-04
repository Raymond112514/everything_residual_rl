import numpy as np

from residual_rl.domain import Policy


class FakePolicy(Policy):
    """Noisy proportional controller toward the fake goal, a chunk of 10 identical-direction actions."""

    def __init__(self, gain=1.0, noise=0.3, seed=0):
        self.gain, self.noise, self.rng = gain, noise, np.random.default_rng(seed)

    def load(self, env):
        pass

    def chunk(self, raw):
        chunk = np.zeros((10, 7), np.float32)
        chunk[:, :3] = self.gain * np.clip(raw["goal"] - raw["pos"], -1, 1)
        return chunk + self.noise * self.rng.standard_normal(chunk.shape).astype(np.float32)
