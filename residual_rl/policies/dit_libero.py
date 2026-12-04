import os
import sys

import numpy as np
import torch

from residual_rl.domain import Policy
from residual_rl.policies import dit_load


class DitLibero(Policy):
    def __init__(self, checkpoint, dit_policy_path, device="cuda"):
        self.checkpoint, self.dit_policy_path, self.device = checkpoint, dit_policy_path, device

    def load(self, env):
        extra = os.path.join(self.dit_policy_path, ".extra_site")
        for p in (extra, self.dit_policy_path):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)

        self.dit = dit_load
        self.agent, self.transform, self.device = dit_load.load_agent(self.checkpoint, self.device)
        self.agent.requires_grad_(False)
        self.task = dit.build_task_tensor(self.agent, env.task_id, env.task.name, self.device)

    def view(self, img):
        rgb = self.dit.env_rgb_to_train(img)
        t = torch.from_numpy(rgb.copy()).float().permute(2, 0, 1) / 255.0
        return self.transform(t)[None].to(self.device)

    @torch.no_grad()
    def chunk(self, raw):
        imgs = {"cam0": self.view(raw["agentview_image"]), "cam1": self.view(raw["robot0_eye_in_hand_image"])}
        state = torch.from_numpy(self.dit.proprio_from_obs(raw))[None].to(self.device)
        chunk = self.agent.decode_policy_actions(self.agent.get_actions(imgs, state, task=self.task))
        return np.clip(chunk[0].float().cpu().numpy(), -1.0, 1.0)
