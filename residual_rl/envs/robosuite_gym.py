import logging

import numpy as np
import robosuite
from robosuite import load_composite_controller_config, macros

logging.getLogger("robosuite").setLevel(logging.ERROR)
macros.IMAGE_CONVENTION = "opencv"

IMAGE_KEYS = ("agentview", "robot0_eye_in_hand")
STATE_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


class RobosuiteGymWrapper:
    """Single-arm Panda robosuite env for lift / can / square residual training."""

    def __init__(self, env_name, camera_size=84):
        alias = {"Can": "PickPlaceCan", "Square": "NutAssemblySquare"}
        env_name = alias.get(env_name, env_name)
        if env_name not in ("Lift", "PickPlaceCan", "NutAssemblySquare"):
            raise ValueError(f"Unknown robosuite environment: {env_name}")

        self.env_name = env_name
        self.camera_size = camera_size
        self.horizon = 1000
        robots = ["Panda"]
        controller = load_composite_controller_config(robot=robots[0])
        if "composite_controller_specific_configs" in controller:
            controller["composite_controller_specific_configs"]["ik_input_ref_frame"] = "world"

        self.env = robosuite.make(
            env_name=env_name,
            robots=robots,
            controller_configs=controller,
            has_renderer=False,
            has_offscreen_renderer=True,
            ignore_done=False,
            use_camera_obs=True,
            control_freq=20,
            camera_names=list(IMAGE_KEYS),
            camera_heights=camera_size,
            camera_widths=camera_size,
            horizon=self.horizon,
            renderer="mujoco",
        )

    def seed(self, seed=None):
        return [seed]

    def reset(self, *, seed=None, options=None):
        return self._process_obs(self.env.reset()), {}

    def step(self, action):
        if hasattr(action, "cpu"):
            action = action.cpu().numpy()
        if getattr(action, "ndim", 1) > 1:
            action = action[0]
        obs, reward, done, info = self.env.step(action)
        success = reward == 1.0
        return self._process_obs(obs), float(reward), bool(success), bool(done), info

    def _process_obs(self, obs):
        state = []
        for key in STATE_KEYS:
            value = obs[key]
            state.append(np.array([value]) if np.ndim(value) == 0 else value)
        processed = {"observation.state": np.concatenate(state).astype(np.float32)}
        for camera in IMAGE_KEYS:
            img = obs[f"{camera}_image"].astype(np.float32) / 255.0
            processed[f"observation.images.{camera}"] = np.transpose(img, (2, 0, 1))
        return processed

    def close(self):
        self.env.close()
