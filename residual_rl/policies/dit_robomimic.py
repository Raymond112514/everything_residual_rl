import json
import os
import sys

import cv2
import numpy as np
import torch

from residual_rl.domain import Policy
from residual_rl.policies.dit_load import load_agent


def jpeg_roundtrip(chw_float):
    rgb = np.rint(chw_float * 255).astype(np.uint8).transpose(1, 2, 0)
    enc = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[:, :, ::-1].copy()


class DitRobomimic(Policy):
    """Frozen DiT trained on a converted Robomimic robobuf. Actions match eval_robomimic_ckpt.py."""

    def __init__(self, checkpoint, dit_policy_path, device="cuda"):
        self.checkpoint, self.dit_policy_path, self.device = checkpoint, dit_policy_path, device

    def load(self, env):
        extra = os.path.join(self.dit_policy_path, ".extra_site")
        for p in (extra, self.dit_policy_path):
            if os.path.isdir(p) and p not in sys.path:
                sys.path.insert(0, p)
        from data4robotics.transforms import get_transform_by_name

        self.agent, _, self.device = load_agent(self.checkpoint, self.device)
        self.agent.requires_grad_(False)
        self.transform = get_transform_by_name("preproc", size=84)
        norm = json.load(open(os.path.join(os.path.dirname(self.checkpoint), "ac_norm.json")))
        self.loc = np.array(norm["loc"], np.float32)
        self.scale = np.array(norm["scale"], np.float32)
        self.cams = ["observation.images.agentview", "observation.images.robot0_eye_in_hand"]

    def _cam(self, raw, key):
        img = jpeg_roundtrip(raw[key])
        t = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
        return self.transform(t)[None].to(self.device)

    def _obs(self, raw):
        imgs = {f"cam{i}": self._cam(raw, key) for i, key in enumerate(self.cams)}
        state = torch.from_numpy(np.asarray(raw["observation.state"], np.float32))[None].to(self.device)
        return imgs, state

    def _denorm(self, ac):
        if hasattr(self.agent, "decode_policy_actions"):
            ac = self.agent.decode_policy_actions(ac)
        ac = np.clip(ac[0].float().cpu().numpy(), -1.0, 1.0)
        return np.clip(ac * self.scale + self.loc, -1.0, 1.0)

    @torch.no_grad()
    def chunk_with_feat(self, raw):
        imgs, state = self._obs(raw)
        feat = self.agent.tokenize_obs(imgs, state, flatten=True)[0].float().cpu().numpy()
        ac = self._denorm(self.agent.get_actions(imgs, state))
        return ac, feat

    @torch.no_grad()
    def chunk(self, raw):
        imgs, state = self._obs(raw)
        return self._denorm(self.agent.get_actions(imgs, state))
