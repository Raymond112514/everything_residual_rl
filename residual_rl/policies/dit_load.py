"""Load a frozen dit-policy checkpoint.

This is the checkpoint half of dit-policy's scripts/rollout_libero_video.py, kept
here so a checkout of dit-policy does not need that script.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import torch
import yaml

TRAIN_IMAGE_SIZE = 128


def _resolve_ckpt(path) -> tuple[Path, str]:
    p = Path(path)
    if p.is_file():
        return p.parent, p.name
    for name in ("latest.ckpt", "model.ckpt"):
        if (p / name).is_file():
            return p, name
    wandb = sorted(p.glob("wandb_*/latest.ckpt"))
    if wandb:
        return wandb[-1].parent, wandb[-1].name
    raise FileNotFoundError(f"No checkpoint under {path}")


def _filter_init_kwargs(cls, cfg: dict) -> dict:
    allowed = set(inspect.signature(cls.__init__).parameters)
    allowed.discard("self")
    out = {}
    for key, value in cfg.items():
        if key == "_target_" or key in allowed:
            out[key] = value
    return out


def _attach_if_empty(agent, state, key, tensor_name, codec_path, attach):
    """Load a side file when the checkpoint buffer is absent or still zero."""
    loaded = key in state["model"]
    empty = (not loaded) or float(getattr(agent, tensor_name).abs().sum()) == 0.0
    if empty and codec_path.is_file():
        attach()
        loaded = True
        empty = float(getattr(agent, tensor_name).abs().sum()) == 0.0
    if not loaded or empty:
        raise FileNotFoundError(
            f"checkpoint is missing {tensor_name}. Expected it in the state dict or {codec_path}"
        )


def load_agent(ckpt_arg, device="cuda:0"):
    import hydra
    from data4robotics.models.diffusion import DiffusionTransformerAgent
    from data4robotics.transforms import get_transform_by_name

    agent_dir, ckpt_name = _resolve_ckpt(ckpt_arg)
    cfg_path = agent_dir / "agent_config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(
            f"missing {cfg_path}. Copy it with the checkpoint; latest.ckpt and ac_norm.json are not enough."
        )
    with open(cfg_path) as f:
        agent_config = yaml.safe_load(f)
    agent = hydra.utils.instantiate(
        _filter_init_kwargs(DiffusionTransformerAgent, agent_config)
    )
    state = torch.load(
        agent_dir / ckpt_name, map_location="cpu", weights_only=False
    )
    missing, unexpected = agent.load_state_dict(state["model"], strict=False)
    if missing or unexpected:
        print(f"load_state_dict missing={len(missing)} unexpected={len(unexpected)}")

    if getattr(agent, "uses_pca", False):
        pca_file = agent_dir / "pca_basis.npz"

        def _attach_pca():
            from data4robotics.action_pca import ActionPCA

            agent.attach_action_pca(ActionPCA.load(str(pca_file)))

        _attach_if_empty(agent, state, "pca_mean", "pca_mean", pca_file, _attach_pca)
        print(
            f"BC-PCA decode μ+Vc  k={agent._pca_k}  "
            f"env_chunk={agent.env_ac_chunk}x{agent._pca_raw_ac_dim}"
        )
    if getattr(agent, "uses_ae", False):
        ae_file = agent_dir / "ae_codec.pt"

        def _attach_ae():
            from data4robotics.action_ae import ActionAE

            agent.attach_action_ae(ActionAE.load(str(ae_file)))

        _attach_if_empty(agent, state, "ae_mean", "ae_mean", ae_file, _attach_ae)
        print(
            f"BC-AE decode dec(z)  k={agent._ae_k} vae={agent._ae_vae}  "
            f"env_chunk={agent.env_ac_chunk}x{agent._ae_raw_ac_dim}"
        )
    if getattr(agent, "uses_flow", False):
        flow_file = agent_dir / "flow_codec.pt"

        def _attach_flow():
            from data4robotics.action_flow import ActionFlow

            agent.attach_action_flow(ActionFlow.load(str(flow_file)))

        _attach_if_empty(agent, state, "flow_mean", "flow_mean", flow_file, _attach_flow)
        print(
            f"BC-Flow decode ODE(ε)  dim={agent.ac_dim} steps={agent._flow_steps}  "
            f"env_chunk={agent.env_ac_chunk}x{agent._flow_raw_ac_dim}"
        )
    if getattr(agent, "uses_subspace", False):
        pca_file = agent_dir / "subspace_pca.npz"

        def _attach_subspace():
            from data4robotics.action_pca import ActionPCA

            agent.attach_subspace(ActionPCA.load(str(pca_file)))

        _attach_if_empty(
            agent, state, "subspace_mean", "subspace_mean", pca_file, _attach_subspace
        )
        print(
            f"subspace diffusion k={agent._subspace_k} frac={agent._subspace_frac} "
            f"noise_dim={agent.diffusion_noise_dim}"
        )

    device_t = torch.device(device)
    agent = agent.eval().to(device_t)
    transform = get_transform_by_name("preproc", size=TRAIN_IMAGE_SIZE)
    print(f"loaded {agent_dir / ckpt_name}  ac_chunk={agent.ac_chunk} ac_dim={agent.ac_dim}")
    return agent, transform, device_t


def proprio_from_obs(obs) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1),
            np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1),
            np.asarray(obs["robot0_eef_quat"], dtype=np.float32).reshape(-1),
        ],
        axis=0,
    )


def env_rgb_to_train(img) -> np.ndarray:
    """Env RGB to the JPEG 128 the LIBERO DiT was trained on."""
    from data4robotics.libero_images import to_train_rgb

    return to_train_rgb(np.asarray(img, dtype=np.uint8))


def build_task_tensor(agent, task_id: int, task_name: str, device):
    """90-d task one-hot, or scene one-hot, when the checkpoint was trained that way."""
    if not getattr(agent, "task_conditioning", False):
        return None
    from data4robotics.task_conditioning import (
        TASK_CONDITIONING_DIMS,
        scene_one_hot,
        text_one_hot,
    )

    mode = getattr(agent, "task_conditioning_mode", "text") or "text"
    hdf5_name = f"{task_name}_demo.hdf5"
    if mode == "text":
        try:
            vec = text_one_hot(hdf5_name)
        except KeyError:
            vec = np.zeros(TASK_CONDITIONING_DIMS["text"], dtype=np.float32)
            vec[int(task_id)] = 1.0
    elif mode == "scene":
        vec = scene_one_hot(hdf5_name)
    else:
        raise ValueError(
            f"Rollout does not auto-build language embeddings (mode={mode}). "
            "Use a text/scene-conditioned checkpoint or pass images-only."
        )
    print(f"task conditioning mode={mode} dim={vec.shape[0]} task_id={task_id}")
    return torch.from_numpy(vec).float().unsqueeze(0).to(device)
