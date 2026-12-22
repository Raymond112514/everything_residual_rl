"""Put robobuf demonstrations into the residual replay buffer.

Each chunk stores the frozen base policy's action and the residual. With a
fixed residual scale the residual is `(demo_action - base_action) / residual_scale`,
clipped to [-1, 1]. With residual_penalty or trainable_lambda the residual is
the unscaled `demo_action - base_action`. The actor and critic train on that residual.
The same n_demos shuffle as dit-policy BC (seed 0) selects the subset when a
count is given.
"""

import json
import os
import pickle
import random

import cv2
import numpy as np
import PIL.Image


def select_demos(trajs, n_demos, seed=0):
    if n_demos is None or int(n_demos) < 0:
        return list(trajs)
    rng = random.Random(int(seed))
    chosen = list(trajs)
    rng.shuffle(chosen)
    return chosen[: int(n_demos)]


def _rgb(jpeg):
    bgr = cv2.imdecode(np.asarray(jpeg), cv2.IMREAD_COLOR)
    return np.ascontiguousarray(bgr[:, :, ::-1])


def _chw(jpeg):
    return _rgb(jpeg).transpose(2, 0, 1).astype(np.float32) / 255.0


def _rl_image(jpeg, image_size):
    img = np.asarray(PIL.Image.fromarray(_rgb(jpeg)).resize((image_size, image_size)))
    return img.transpose(2, 0, 1)[None]


def _raw(obs, cameras):
    raw = {cameras[i]: _chw(obs[f"enc_cam_{i}"]) for i in range(len(cameras))}
    raw["observation.state"] = np.asarray(obs["state"], np.float32)
    return raw


def _chunk_actions(actions, chunk_len):
    if len(actions) >= chunk_len:
        return np.stack(actions[:chunk_len]).astype(np.float32)
    pad = [actions[-1]] * (chunk_len - len(actions))
    return np.stack(list(actions) + pad).astype(np.float32)


def load_demos(domain, path, residual_scale, n_demos=-1, seed=0, use_base_feat=False,
               residual_penalty=False, trainable_lambda=False):
    """Load demo chunks as residual transitions.

    Default: u = clip((demo - base) / residual_scale, -1, 1).
    residual_penalty or trainable_lambda: u = demo - base, matching
    action = base + residual. Trainable lambda stores the executed residual.
    """
    with open(path, "rb") as handle:
        trajs = pickle.load(handle)
    trajs = select_demos(trajs, n_demos, seed)
    folder = os.path.dirname(path)
    meta_path = os.path.join(folder, "meta.json")
    norm_path = os.path.join(folder, "ac_norm.json")
    cameras = json.load(open(meta_path))["cameras"]
    norm = json.load(open(norm_path))
    loc = np.asarray(norm["loc"], np.float32)
    scale = np.asarray(norm["scale"], np.float32)
    spec = domain.spec()
    chunk_len, image_size = spec.chunk_len, spec.image_size
    transitions = []
    cached = {}

    def at(traj_i, index, obs):
        key = (traj_i, index)
        if key not in cached:
            raw = _raw(obs, cameras)
            if use_base_feat:
                base, feat = domain.base_chunk_with_feat(raw)
                rl = {"feat": feat, "state": np.asarray(obs["state"], np.float32)}
            else:
                base = np.asarray(domain.base_chunk(raw), np.float32)
                rl = {"image": _rl_image(obs["enc_cam_0"], image_size),
                      "state": np.asarray(obs["state"], np.float32)}
            cached[key] = (np.asarray(base, np.float32), rl)
        return cached[key]

    for traj_i, traj in enumerate(trajs):
        for start in range(0, len(traj), chunk_len):
            steps = traj[start:start + chunk_len]
            obs = steps[0][0]
            actions = [np.clip(a * scale + loc, -1.0, 1.0) for _, a, _ in steps]
            demo = _chunk_actions(actions, chunk_len)
            base, rl = at(traj_i, start, obs)
            if residual_penalty or trainable_lambda:
                u = (demo - base).reshape(-1).astype(np.float32)
            else:
                u = np.clip((demo - base) / residual_scale, -1.0, 1.0).reshape(-1).astype(np.float32)
            done = start + chunk_len >= len(traj) or any(r >= 1.0 for _, _, r in steps)
            if done:
                nobs, nbase = rl, np.zeros_like(base)
            else:
                nxt = traj[start + chunk_len][0]
                nbase, nobs = at(traj_i, start + chunk_len, nxt)
            transitions.append(dict(obs=rl, nobs=nobs, base=base, nbase=nbase, u=u,
                                    r=0.0 if done else -1.0, term=float(done)))
            if len(transitions) % 2000 == 0:
                print(dict(phase="demos_progress", transitions=len(transitions)), flush=True)
    return transitions
