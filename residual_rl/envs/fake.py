import numpy as np

from residual_rl.domain import Env, Spec


class FakeEnv(Env):
    """Instant synthetic env for checking the training and logging path without a simulator.

    A point moves in 3D by the summed first three action dims of each step; success when it is within
    `radius` of the goal. Frames and images are synthetic renderings of the point."""

    def __init__(self, image_size, seed, max_steps=60, radius=0.5, camera_size=128):
        self.image_size, self.max_steps, self.radius, self.camera_size = image_size, max_steps, radius, camera_size
        self.rng = np.random.default_rng(seed)

    def spec(self, chunk_len):
        return Spec(chunk_len, 7, 8, 1, self.image_size)

    def load(self):
        pass

    def reset(self):
        self.t, self.pos = 0, np.zeros(3)
        self.goal = self.rng.uniform(-1.0, 1.0, 3)
        return dict(pos=self.pos.copy(), goal=self.goal.copy(), t=0)

    def render(self, size):
        img = np.full((size, size, 3), 30, np.uint8)
        for p, color in ((self.goal, (0, 255, 0)), (self.pos, (255, 60, 60))):
            x, y = np.clip(((p[:2] + 3) / 6 * size).astype(int), 2, size - 3)
            img[y - 2 : y + 3, x - 2 : x + 3] = color
        return img

    def rl_obs(self, raw):
        state = np.concatenate([raw["pos"], raw["goal"], [raw["t"] / self.max_steps, 0.0]]).astype(np.float32)
        return {"image": self.render(self.image_size).transpose(2, 0, 1)[None], "state": state}

    def step_chunk(self, action, frames=None):
        for a in action:
            self.pos = self.pos + 0.05 * a[:3]
            self.t += 1
            if frames is not None:
                frames.append(self.render(self.camera_size))
            if np.linalg.norm(self.pos - self.goal) < self.radius:
                break
        success = bool(np.linalg.norm(self.pos - self.goal) < self.radius)
        return dict(pos=self.pos.copy(), goal=self.goal.copy(), t=self.t), success, self.t >= self.max_steps
