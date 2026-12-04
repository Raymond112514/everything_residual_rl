import ctypes
import math
import os

import numpy as np
import PIL.Image
import torch

from residual_rl.domain import Env, Spec


def quat2axisangle(quat):
    quat = np.array(quat, dtype=np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return quat[:3] * 2.0 * math.acos(quat[3]) / den


def show_visual_geoms(sim):
    """Keep geom group 1 and hide group 0.

    MuJoCo 2.3.7 exposes MjvOption.geomgroup as a numpy view with stride 0, so robosuite's
    `geomgroup[0] = 0` writes only the first byte and the following `geomgroup[1] = 1` puts
    it back. Group 0 is the green collision mesh, which then covers the white visual mesh.
    """
    flags = (ctypes.c_uint8 * 6).from_address(sim._render_context_offscreen.vopt.geomgroup.ctypes.data)
    flags[0] = 0
    flags[1] = 1


def libero_state(raw):
    return np.concatenate(
        (raw["robot0_eef_pos"], quat2axisangle(raw["robot0_eef_quat"]), raw["robot0_gripper_qpos"])
    ).astype(np.float32)


class LiberoEnv(Env):
    def __init__(self, task_id, image_size, seed, camera_size, max_steps, wait_steps, init_states,
                 suite="libero_90"):
        self.task_id, self.image_size, self.seed, self.suite = task_id, image_size, seed, suite
        self.camera_size, self.max_steps, self.wait_steps = camera_size, max_steps, wait_steps
        self.use_init_states = init_states
        self.rng = np.random.default_rng(seed)

    def spec(self, chunk_len):
        return Spec(chunk_len, 7, 8, 1, self.image_size)

    def load(self):
        from libero.libero import get_libero_path
        from libero.libero.benchmark import get_benchmark
        from libero.libero.envs import OffScreenRenderEnv

        self.task = get_benchmark(self.suite)(0).get_task(self.task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), self.task.problem_folder, self.task.bddl_file)
        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl, camera_heights=self.camera_size, camera_widths=self.camera_size
        )
        rs = self.env.env
        reset_internal = rs._reset_internal

        def reset_internal_visual():
            reset_internal()
            show_visual_geoms(rs.sim)

        rs._reset_internal = reset_internal_visual
        self.env.seed(self.seed)
        self.init_states = None
        if self.use_init_states:
            path = os.path.join(get_libero_path("init_states"), self.task.problem_folder,
                                self.task.init_states_file)
            self.init_states = np.asarray(torch.load(path, weights_only=False))

    def reset(self):
        raw = self.env.reset()
        if self.init_states is not None:
            raw = self.env.set_init_state(self.init_states[self.rng.integers(len(self.init_states))])
        for _ in range(self.wait_steps):
            raw = self.env.step(np.zeros(7, np.float32))[0]
        self.t = 0
        return raw

    def rl_obs(self, raw):
        img = np.ascontiguousarray(raw["agentview_image"][::-1, ::-1])
        img = np.asarray(PIL.Image.fromarray(img).resize((self.image_size, self.image_size)))
        return {"image": img.transpose(2, 0, 1)[None], "state": libero_state(raw)}

    def step_chunk(self, action, frames=None):
        for a in action:
            raw, reward, done, _ = self.env.step(a)
            self.t += 1
            if frames is not None:
                frame = np.ascontiguousarray(raw["agentview_image"][::-1, ::-1])
                frames.append(np.asarray(PIL.Image.fromarray(frame).resize((128, 128))))
            if done:
                break
        success = bool(done and reward == 1)
        return raw, success, self.t >= self.max_steps
