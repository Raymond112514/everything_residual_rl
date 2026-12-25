import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Optional

import numpy as np


RESIDUAL_OBS_MODES = ("base_action", "base_action_phase", "queue")


@dataclass(frozen=True)
class Spec:
    chunk_len: int
    action_dim: int
    state_dim: int
    cameras: int
    image_size: int
    base_chunk_len: int = 0
    base_dim: int = 0

    @property
    def residual_dim(self):
        return self.chunk_len * self.action_dim

    @property
    def context_dim(self):
        return self.base_dim or self.residual_dim


class Env(ABC):
    @abstractmethod
    def spec(self, chunk_len: int) -> Spec:
        """Shapes only. Must work before load."""

    @abstractmethod
    def load(self) -> None:
        """Build the simulator."""

    @abstractmethod
    def reset(self) -> Any:
        """Start an episode and return the raw observation."""

    @abstractmethod
    def rl_obs(self, raw: Any) -> dict:
        """{"image": uint8 (cameras, 3, H, W), "state": float32 (state_dim,)}."""

    @abstractmethod
    def step_chunk(self, action: np.ndarray, frames: Optional[list] = None) -> tuple[Any, bool, bool]:
        """Execute a (chunk_len, action_dim) chunk. Returns raw, success, truncated.
        If frames is a list, append one uint8 (H, W, 3) RGB frame per env step."""


class Policy(ABC):
    @abstractmethod
    def load(self, env: Env) -> None:
        """Load the frozen base policy. The env is built and may be inspected."""

    @abstractmethod
    def chunk(self, raw: Any) -> np.ndarray:
        """At least (chunk_len, action_dim) actions for the raw observation."""


class Domain:
    def __init__(
        self,
        env: Env,
        policy: Policy,
        chunk_len: int,
        residual_chunk_len: Optional[int] = None,
        residual_obs: str = "base_action",
    ):
        residual_chunk_len = int(residual_chunk_len or chunk_len)
        if residual_chunk_len < 1:
            raise ValueError(f"residual_chunk_len must be >= 1, got {residual_chunk_len}")
        if chunk_len % residual_chunk_len != 0:
            raise ValueError(
                f"residual_chunk_len={residual_chunk_len} must divide base chunk_len={chunk_len}"
            )
        if residual_obs not in RESIDUAL_OBS_MODES:
            raise ValueError(f"unknown residual_obs {residual_obs!r}, expected one of {RESIDUAL_OBS_MODES}")
        self.env, self.policy = env, policy
        self.base_chunk_len = int(chunk_len)
        self.residual_chunk_len = residual_chunk_len
        self.chunk_len = residual_chunk_len
        self.residual_obs = residual_obs

    def spec(self) -> Spec:
        spec = self.env.spec(self.residual_chunk_len)
        return Spec(
            spec.chunk_len,
            spec.action_dim,
            spec.state_dim,
            spec.cameras,
            spec.image_size,
            base_chunk_len=self.base_chunk_len,
            base_dim=self.context_dim(spec.action_dim),
        )

    def context_dim(self, action_dim: int) -> int:
        if self.residual_obs == "queue":
            return self.base_chunk_len * action_dim + self.base_chunk_len + 1
        dim = self.residual_chunk_len * action_dim
        if self.residual_obs == "base_action_phase":
            dim += self.base_chunk_len // self.residual_chunk_len
        return dim

    def residual_context(self, base_chunk, idx: int) -> np.ndarray:
        """Augmented residual input built from the open-loop base plan and phase."""
        base_chunk = np.asarray(base_chunk, dtype=np.float32)
        action_dim = base_chunk.shape[1]
        if self.residual_obs == "queue":
            remain = np.zeros((self.base_chunk_len, action_dim), np.float32)
            mask = np.zeros(self.base_chunk_len, np.float32)
            left = self.base_chunk_len - idx
            remain[:left] = base_chunk[idx:]
            mask[:left] = 1.0
            phase = np.array([idx / self.base_chunk_len], np.float32)
            return np.concatenate([remain.reshape(-1), mask, phase])
        sl = base_chunk[idx : idx + self.residual_chunk_len].reshape(-1)
        if self.residual_obs == "base_action_phase":
            phase = np.zeros(self.base_chunk_len // self.residual_chunk_len, np.float32)
            phase[idx // self.residual_chunk_len] = 1.0
            return np.concatenate([sl, phase])
        return sl

    def base_slice(self, base_chunk, idx: int) -> np.ndarray:
        return np.asarray(base_chunk[idx : idx + self.residual_chunk_len], dtype=np.float32)

    def load_policy(self) -> None:
        self.env.load()
        self.policy.load(self.env)

    def reset(self):
        return self.env.reset()

    def base_chunk(self, raw) -> np.ndarray:
        chunk = np.asarray(self.policy.chunk(raw), dtype=np.float32)
        assert chunk.shape[0] >= self.base_chunk_len and chunk.shape[1] == self.spec().action_dim, chunk.shape
        return chunk[: self.base_chunk_len]

    def base_chunk_with_feat(self, raw) -> tuple[np.ndarray, np.ndarray]:
        chunk, feat = self.policy.chunk_with_feat(raw)
        chunk = np.asarray(chunk, dtype=np.float32)
        assert chunk.shape[0] >= self.base_chunk_len and chunk.shape[1] == self.spec().action_dim, chunk.shape
        return chunk[: self.base_chunk_len], np.asarray(feat, dtype=np.float32).reshape(-1)

    def rl_obs(self, raw) -> dict:
        return self.env.rl_obs(raw)

    def step_chunk(self, action, frames=None):
        return self.env.step_chunk(action, frames)


ENVS = {
    "libero": "residual_rl.envs.libero:LiberoEnv",
    "robomimic": "residual_rl.envs.robomimic:RobomimicEnv",
    "fake": "residual_rl.envs.fake:FakeEnv",
}
POLICIES = {
    "pi05_libero": "residual_rl.policies.pi05_libero:Pi05Libero",
    "dit_libero": "residual_rl.policies.dit_libero:DitLibero",
    "dit_robomimic": "residual_rl.policies.dit_robomimic:DitRobomimic",
    "fake": "residual_rl.policies.fake:FakePolicy",
}


def _build(registry: dict, entry: dict, **extra):
    module, cls = registry[entry["name"]].split(":")
    return getattr(import_module(module), cls)(**entry.get("args", {}), **extra)


def make_domain(entry: dict, residual_chunk_len=None, residual_obs=None, **env_extra) -> Domain:
    return Domain(
        _build(ENVS, entry["env"], **env_extra),
        _build(POLICIES, entry["policy"]),
        entry["chunk_len"],
        residual_chunk_len=residual_chunk_len or entry.get("residual_chunk_len"),
        residual_obs=residual_obs or entry.get("residual_obs") or "base_action",
    )


def task_name(entry: dict) -> str:
    """Wandb group for a domain entry: libero_task6, robomimic_can.

    RRL_N_DEMOS, when set, is appended so a 50-demo base is robomimic_can_n50.
    """
    env = entry["env"]
    kind = env["name"]
    args = env.get("args") or {}
    if kind == "libero":
        name = f"libero_task{int(args['task_id'])}"
    elif kind == "robomimic":
        name = f"robomimic_{args['task']}"
    elif kind == "fake":
        name = "fake"
    else:
        raise KeyError(f"no task name registered for env {kind}")
    n = os.environ.get("RRL_N_DEMOS", "").strip()
    if n:
        name = f"{name}_n{n}"
    return name
