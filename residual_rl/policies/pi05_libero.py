import numpy as np

from residual_rl.domain import Policy
from residual_rl.envs.libero import libero_state


class Pi05Libero(Policy):
    def __init__(self, checkpoint, config="pi05_libero"):
        self.checkpoint, self.config = checkpoint, config

    def load(self, env):
        from openpi.policies import policy_config
        from openpi.training import config as openpi_config

        self.prompt = str(env.task.language)
        self.policy = policy_config.create_trained_policy(openpi_config.get_config(self.config), self.checkpoint)

    def chunk(self, raw):
        from openpi_client import image_tools

        def view(key):
            img = np.ascontiguousarray(raw[key][::-1, ::-1])
            return image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224))

        return self.policy.infer({
            "observation/image": view("agentview_image"),
            "observation/wrist_image": view("robot0_eye_in_hand_image"),
            "observation/state": libero_state(raw),
            "prompt": self.prompt,
        })["actions"]
