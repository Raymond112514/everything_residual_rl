import importlib.util

import numpy as np
import PIL.Image

from residual_rl.domain import Env, Spec

ENV_NAMES = {"lift": "Lift", "can": "PickPlaceCan", "square": "NutAssemblySquare"}
RESFIT_ENV = "/global/home/users/r112358/residual-offpolicy-rl/resfit/dexmg/environments/dexmg.py"


def robosuite_env():
    spec = importlib.util.spec_from_file_location("resfit_dexmg_env", RESFIT_ENV)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.RobosuiteGymWrapper


class RobomimicEnv(Env):
    """Robomimic lift/can/square via the same robosuite wrapper the DiT eval uses."""

    def __init__(self, task, image_size, seed, camera_size=84, max_steps=400):
        self.task, self.image_size, self.seed = task, image_size, seed
        self.camera_size, self.max_steps = camera_size, max_steps
        if task not in ENV_NAMES:
            raise ValueError(f"unknown robomimic task {task}")

    def spec(self, chunk_len):
        return Spec(chunk_len, 7, 9, 1, self.image_size)

    def load(self):
        self.env = robosuite_env()(env_name=ENV_NAMES[self.task], camera_size=self.camera_size)
        self.env.horizon = self.max_steps
        self.env.env.horizon = self.max_steps
        self.env.seed(self.seed)

    def reset(self):
        raw, _ = self.env.reset()
        self.t = 0
        return raw

    def _view(self, raw):
        chw = raw["observation.images.agentview"]
        img = np.rint(chw * 255).astype(np.uint8).transpose(1, 2, 0)
        return np.ascontiguousarray(img)

    def rl_obs(self, raw):
        img = np.asarray(PIL.Image.fromarray(self._view(raw)).resize((self.image_size, self.image_size)))
        return {"image": img.transpose(2, 0, 1)[None], "state": np.asarray(raw["observation.state"], np.float32)}

    def step_chunk(self, action, frames=None):
        raw, success = None, False
        for a in action:
            raw, _, _, _, _ = self.env.step(a)
            self.t += 1
            if frames is not None:
                frame = self._view(raw)
                frames.append(np.asarray(PIL.Image.fromarray(frame).resize((128, 128))))
            success = bool(self.env.env._check_success())
            if success or self.t >= self.max_steps:
                break
        return raw, success, self.t >= self.max_steps and not success
