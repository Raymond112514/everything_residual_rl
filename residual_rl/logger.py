import os
import tempfile

import numpy as np


def write_mp4(path, frames, fps):
    """Write (T, H, W, 3) uint8 frames. wandb's raw-array path needs moviepy, which residual_rl lacks."""
    frames = np.ascontiguousarray(frames)
    try:
        import imageio.v2 as imageio

        imageio.mimwrite(path, frames, fps=fps, codec="libx264", macro_block_size=None)
        if os.path.getsize(path) > 0:
            return
    except Exception:
        pass
    try:
        import cv2

        height, width = frames.shape[1:3]
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        if writer.isOpened():
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            if os.path.getsize(path) > 0:
                return
    except Exception:
        pass
    import subprocess

    height, width = frames.shape[1:3]
    subprocess.run(
        ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-vcodec", "libx264",
         "-pix_fmt", "yuv420p", path],
        input=frames.tobytes(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )


def episodes_video(media, border=4):
    """All recorded episodes back to back as (T, H, W, 3); a green or red border marks success or failure."""
    clips = []
    for m in media:
        clip = m["frames"].copy()
        clip[:, :border] = clip[:, -border:] = clip[:, :, :border] = clip[:, :, -border:] = (
            (0, 200, 0) if m["success"] else (220, 0, 0)
        )
        clips.append(clip)
    return np.concatenate(clips)


def reward_value_image(media):
    """dsrl_pi0 style PNG, one block per episode stacked vertically: key frames, Q of each critic, reward."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    n = len(media)
    fig = Figure(figsize=(8, 7 * n))
    canvas = FigureCanvasAgg(fig)
    axs = fig.subplots(3 * n, 1, gridspec_kw=dict(height_ratios=[1.2, 2, 1.2] * n))
    for k, m in enumerate(media):
        frames_ax, q_ax, r_ax = axs[3 * k : 3 * k + 3]
        picks = np.linspace(0, len(m["frames"]) - 1, 4).astype(int)
        frames_ax.imshow(np.concatenate(list(m["frames"][picks]), axis=1))
        frames_ax.axis("off")
        frames_ax.set_title(f"episode {k}: {'success' if m['success'] else 'fail'}, {len(m['reward'])} chunks")
        for i in range(m["q"].shape[1]):
            q_ax.plot(m["q"][:, i], linestyle="--", marker="o", label=f"critic {i}")
        q_ax.set_ylabel("q values")
        q_ax.legend()
        r_ax.plot(m["reward"], linestyle="--", marker="o")
        r_ax.set_ylabel("rewards")
        r_ax.set_xlabel("chunk")
        for ax in (q_ax, r_ax):
            ax.set_xlim([0, len(m["reward"])])
    fig.tight_layout()
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


class Logger:
    """Optional wandb sink. Every method is a no-op when cfg is None."""

    def __init__(self, cfg=None, name=None, group=None, config=None, out_dir=None):
        self.cfg = cfg
        self.media_episodes = int(cfg.get("media_episodes", 0)) if cfg else 0
        if cfg:
            import wandb

            self.wandb = wandb
            wandb.init(project=cfg["project"], entity=cfg.get("entity"), name=name, group=group, config=config,
                       dir=out_dir)

    def log(self, values, step):
        if self.cfg:
            self.wandb.log(values, step=step)

    def config(self, values):
        if self.cfg:
            self.wandb.config.update(values, allow_val_change=True)

    def line(self, name, xs, ys, title, xname, step):
        if self.cfg:
            chart = self.wandb.plot.line_series(xs=xs, ys=list(ys.values()), keys=list(ys), title=title, xname=xname)
            self.wandb.log({name: chart}, step=step)

    def video(self, name, frames, caption, step, fps=20):
        if self.cfg:
            path = os.path.join(tempfile.mkdtemp(prefix="rrlvid_"), f"{name.replace('/', '_')}_{step}.mp4")
            write_mp4(path, frames, fps)
            video = self.wandb.Video(path, fps=fps, format="mp4", caption=caption)
            self.wandb.log({name: video}, step=step)

    def image(self, name, array, caption, step):
        if self.cfg:
            self.wandb.log({name: self.wandb.Image(array, caption=caption)}, step=step)

    def finish(self):
        if self.cfg:
            self.wandb.finish()
