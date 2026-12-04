import copy
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from residual_rl.logger import Logger, episodes_video, reward_value_image

LATENT = 50


@dataclass
class Cfg:
    domain: str
    map: str
    residual_scale: float
    utd: int
    seed: int
    pca_k: int
    warmup_episodes: int
    batch_size: int
    actor_lr: float
    critic_lr: float
    alpha_lr: float
    init_alpha: float
    gamma: float
    tau: float
    hidden_dims: tuple
    cnn_channels: tuple
    num_critics: int
    buffer_size: int
    max_env_steps: int
    eval_every_env_steps: int
    eval_episodes: int
    out_dir: str


def mlp(i, hidden, o):
    layers, c = [], i
    for h in hidden:
        layers += [nn.Linear(c, h), nn.ReLU()]
        c = h
    return nn.Sequential(*layers, nn.Linear(c, o))


class Encoder(nn.Module):
    def __init__(self, in_ch, size, channels):
        super().__init__()
        convs, c = [], in_ch
        for k, ch in enumerate(channels):
            convs += [nn.Conv2d(c, ch, 3, stride=2 if k == 0 else 1), nn.ReLU()]
            c = ch
        self.conv = nn.Sequential(*convs, nn.Flatten())
        with torch.no_grad():
            n = self.conv(torch.zeros(1, in_ch, size, size)).shape[1]
        self.fc = nn.Sequential(nn.Linear(n, LATENT), nn.LayerNorm(LATENT), nn.Tanh())

    def forward(self, img):
        return self.fc(self.conv(img))


class Actor(nn.Module):
    def __init__(self, spec, chunk_dim, dim, cfg):
        super().__init__()
        self.enc = Encoder(spec.cameras * 3, spec.image_size, cfg.cnn_channels)
        self.net = mlp(LATENT + spec.state_dim + chunk_dim, cfg.hidden_dims, 2 * dim)

    def forward(self, img, state, base, deterministic=False):
        mu, log_std = self.net(torch.cat([self.enc(img), state, base], -1)).chunk(2, -1)
        std = log_std.clamp(-5, 2).exp()
        x = mu if deterministic else mu + std * torch.randn_like(mu)
        logp = (-0.5 * ((x - mu) / std) ** 2 - std.log() - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp -= (2 * (math.log(2) - x - F.softplus(-2 * x))).sum(-1)
        return torch.tanh(x), logp, mu, std


class Critic(nn.Module):
    def __init__(self, spec, chunk_dim, cfg):
        super().__init__()
        self.enc = Encoder(spec.cameras * 3, spec.image_size, cfg.cnn_channels)
        self.qs = nn.ModuleList(
            mlp(LATENT + spec.state_dim + chunk_dim, cfg.hidden_dims, 1) for _ in range(cfg.num_critics)
        )

    def forward(self, img, state, action, detach_enc=False):
        z = self.enc(img)
        z = z.detach() if detach_enc else z
        x = torch.cat([z, state, action], -1)
        return torch.stack([q(x).squeeze(-1) for q in self.qs])


def random_shift(x, pad=4):
    n, _, h, w = x.shape
    x = F.pad(x, (pad,) * 4, mode="replicate")
    eps = 1.0 / (h + 2 * pad)
    ar = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * pad, device=x.device)[:h]
    ar = ar.unsqueeze(0).repeat(h, 1).unsqueeze(2)
    grid = torch.cat([ar, ar.transpose(1, 0)], 2).unsqueeze(0).repeat(n, 1, 1, 1)
    shift = torch.randint(0, 2 * pad + 1, (n, 1, 1, 2), device=x.device).float() * (2.0 / (h + 2 * pad))
    return F.grid_sample(x, grid + shift, padding_mode="zeros", align_corners=False)


class Buffer:
    def __init__(self, size, spec, chunk_dim, dim):
        ch, s = spec.cameras * 3, spec.image_size
        z = lambda *shape, dt=np.float32: np.zeros((size, *shape), dt)
        self.d = dict(
            img=z(ch, s, s, dt=np.uint8), nimg=z(ch, s, s, dt=np.uint8),
            state=z(spec.state_dim), nstate=z(spec.state_dim),
            base=z(chunk_dim), nbase=z(chunk_dim), u=z(dim), r=z(), term=z(),
        )
        self.size, self.n, self.i, self.dim = size, 0, 0, dim

    def add(self, t):
        u = np.zeros(self.dim, np.float32) if t["u"] is None else t["u"]
        row = dict(
            img=t["obs"]["image"].reshape(-1, *t["obs"]["image"].shape[2:]), state=t["obs"]["state"],
            nimg=t["nobs"]["image"].reshape(-1, *t["nobs"]["image"].shape[2:]), nstate=t["nobs"]["state"],
            base=t["base"].reshape(-1), nbase=t["nbase"].reshape(-1), u=u, r=t["r"], term=t["term"],
        )
        for k, v in row.items():
            self.d[k][self.i] = v
        self.i = (self.i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch_size, device):
        idx = np.random.randint(0, self.n, batch_size)
        return {k: torch.as_tensor(v[idx], device=device) for k, v in self.d.items()}


class Agent:
    def __init__(self, spec, amap, cfg, device):
        chunk_dim = spec.chunk_len * spec.action_dim
        self.spec, self.cfg, self.device = spec, cfg, device
        self.amap = amap.to(device)
        self.actor = Actor(spec, chunk_dim, amap.dim, cfg).to(device)
        self.critic = Critic(spec, chunk_dim, cfg).to(device)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(cfg.init_alpha), device=device, requires_grad=True)
        self.target_entropy = -0.5 * amap.dim
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), cfg.critic_lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], cfg.alpha_lr)

    def execute_t(self, base, u):
        return base + self.cfg.residual_scale * self.amap.decode(u)

    def prep(self, obs, base):
        img = torch.as_tensor(obs["image"], device=self.device).reshape(1, -1, *obs["image"].shape[2:])
        state = torch.as_tensor(obs["state"], device=self.device)[None]
        base = torch.as_tensor(base, device=self.device).reshape(1, -1)
        return img.float() / 255 - 0.5, state, base

    @torch.no_grad()
    def act(self, obs, base, deterministic=False):
        img, state, b = self.prep(obs, base)
        return self.actor(img, state, b, deterministic)[0][0].cpu().numpy()

    @torch.no_grad()
    def execute(self, base, u):
        b = torch.as_tensor(base, device=self.device).reshape(1, -1)
        a = self.execute_t(b, torch.as_tensor(u, device=self.device)[None])
        return a.reshape(base.shape).cpu().numpy()

    @torch.no_grad()
    def q_values(self, transitions):
        """Critic values (chunks, num_critics) of the chunks that were executed."""
        out = []
        for t in transitions:
            img, state, base = self.prep(t["obs"], t["base"])
            u = torch.as_tensor(t["u"], device=self.device)[None]
            out.append(self.critic(img, state, self.execute_t(base, u))[:, 0].cpu().numpy())
        return np.stack(out)

    def update(self, b, diag=False):
        """One SAC step. With diag=True also returns the namespaced training metrics (else None)."""
        cfg = self.cfg
        img = random_shift(b["img"].float() / 255 - 0.5)
        nimg = random_shift(b["nimg"].float() / 255 - 0.5)
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            nu, nlogp, _, _ = self.actor(nimg, b["nstate"], b["nbase"])
            nq = self.critic_t(nimg, b["nstate"], self.execute_t(b["nbase"], nu)).min(0).values
            bonus = -alpha * nlogp
            y = b["r"] + cfg.gamma * (1 - b["term"]) * (nq + bonus)
        q = self.critic(img, b["state"], self.execute_t(b["base"], b["u"]))
        critic_loss = ((q - y) ** 2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        if diag:
            critic_gn = nn.utils.clip_grad_norm_(self.critic.parameters(), float("inf"))
        self.critic_opt.step()

        u, logp, mu, std = self.actor(img, b["state"], b["base"])
        resid = cfg.residual_scale * self.amap.decode(u)
        qpi = self.critic(img, b["state"], b["base"] + resid, detach_enc=True).min(0).values
        entropy_term, critic_term = (alpha * logp).mean(), (-qpi).mean()
        actor_loss = entropy_term + critic_term
        self.actor_opt.zero_grad()
        actor_loss.backward(retain_graph=diag)
        if diag:
            params = list(self.actor.parameters())
            actor_gn = nn.utils.clip_grad_norm_(params, float("inf"))

            def grad_norm(term):
                grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
                return torch.sqrt(sum((g**2).sum() for g in grads if g is not None))

            entropy_gn, critic_term_gn = grad_norm(entropy_term), grad_norm(critic_term)
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_t.parameters()):
                pt.lerp_(p, cfg.tau)
        if not diag:
            return None

        with torch.no_grad():
            entropy = -logp.mean()
            rn = resid.norm(dim=-1)
            stats = {
                "critic_training/critic_loss": critic_loss,
                "critic_training/critic_grad_norm": critic_gn,
                "critic_training/q": q.mean(),
                "critic_training/target_q": y.mean(),
                "critic_training/target_minq_term": nq.mean(),
                "critic_training/target_entropy_term": bonus.mean(),
                "critic_training/next_actions_mean": nu.mean(),
                "critic_training/next_actions_std": nu.std(),
                "critic_training/next_actions_min": nu.min(),
                "critic_training/next_actions_max": nu.max(),
                "actor_training/actor_loss": actor_loss,
                "actor_training/actor_entropy_term": entropy_term,
                "actor_training/actor_critic_term": critic_term,
                "actor_training/actor_grad_norm": actor_gn,
                "actor_training/entropy_term_grad_norm": entropy_gn,
                "actor_training/critic_term_grad_norm": critic_term_gn,
                "actor_training/entropy": entropy,
                "actor_training/entropy_gap": entropy - self.target_entropy,
                "actor_training/temperature": alpha,
                "actor_training/mean_pi_norm": mu.norm(dim=-1).mean(),
                "actor_training/mean_pi_avg": mu.mean(),
                "actor_training/mean_pi_max": mu.max(),
                "actor_training/mean_pi_min": mu.min(),
                "actor_training/std_pi_norm": std.norm(dim=-1).mean(),
                "actor_training/std_pi_avg": std.mean(),
                "actor_training/std_pi_max": std.max(),
                "actor_training/std_pi_min": std.min(),
                "residual/l1_magnitude": resid.abs().sum(-1).mean(),
                "residual/l2_magnitude": rn.mean(),
                "residual/to_base_ratio": (rn / b["base"].norm(dim=-1).clamp_min(1e-8)).mean(),
            }
        return {k: float(v) for k, v in stats.items()}


def episode(domain, agent=None, deterministic=False, frames=None):
    raw = domain.reset()
    obs, base = domain.rl_obs(raw), domain.base_chunk(raw)
    while True:
        u = None if agent is None else agent.act(obs, base, deterministic)
        raw, success, truncated = domain.step_chunk(base if u is None else agent.execute(base, u), frames)
        nobs = domain.rl_obs(raw)
        nbase = np.zeros_like(base) if success else domain.base_chunk(raw)
        yield dict(obs=obs, base=base, u=u, r=0.0 if success else -1.0, term=float(success), nobs=nobs, nbase=nbase)
        if success or truncated:
            return
        obs, base = nobs, nbase


def evaluate(domain, agent, episodes, record=0):
    """Deterministic rollouts. Returns metrics, and media for the first `record` episodes."""
    wins, lengths, returns, win_lengths, media = 0, [], [], [], []
    for k in range(episodes):
        frames = [] if k < record else None
        ts = list(episode(domain, agent, deterministic=True, frames=frames))
        win = ts[-1]["term"] > 0
        lengths.append(len(ts) * domain.chunk_len)
        returns.append(sum(t["r"] for t in ts))
        wins += win
        if win:
            win_lengths.append(lengths[-1])
        if frames is not None:
            media.append(dict(frames=np.stack(frames), q=agent.q_values(ts), success=bool(win),
                              reward=np.array([t["r"] for t in ts])))
    metrics = dict(success_rate=wins / episodes, avg_return=float(np.mean(returns)),
                   avg_episode_len=float(np.mean(lengths)), throughput=1000.0 * wins / sum(lengths))
    if win_lengths:
        metrics["mean_successful_episode_len"] = float(np.mean(win_lengths))
    return metrics, media


def log_basis(logger, amap, step):
    logger.log({"basis/num_components": amap.dim}, step)
    evr = getattr(amap, "evr", None)
    if evr is None:
        return
    assert (np.diff(evr) <= 1e-9).all(), "explained variance must be non-increasing"
    logger.log({"basis/total_explained_variance": float(evr[: amap.dim].sum())}, step)
    logger.line("basis/explained_variance_curve", list(range(len(evr))), {"explained_variance": evr.tolist()},
                f"Explained variance per component (K={amap.dim})", "component", step)


def train(domain, amap, cfg, logger=None):
    logger = logger or Logger()
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = domain.spec()
    chunk_dim = spec.chunk_len * spec.action_dim
    os.makedirs(cfg.out_dir, exist_ok=True)
    log = open(os.path.join(cfg.out_dir, "log.jsonl"), "a")
    t_start = time.time()

    def write(**kw):
        log.write(json.dumps(kw) + "\n")
        log.flush()
        print(kw, flush=True)

    domain.load_policy()
    warmup = [t for _ in range(cfg.warmup_episodes) for t in episode(domain)]
    amap.fit(np.stack([t["base"].reshape(-1) for t in warmup]))
    env_steps = len(warmup) * spec.chunk_len
    write(phase="warmup", env_steps=env_steps, chunks=len(warmup), actor_dim=amap.dim)
    log_basis(logger, amap, env_steps)

    agent = Agent(spec, amap, cfg, device)
    logger.config(dict(chunk_dim=chunk_dim, actor_dim=amap.dim, target_entropy=agent.target_entropy))
    buffer = Buffer(cfg.buffer_size, spec, chunk_dim, amap.dim)
    for t in warmup:
        buffer.add(t)

    def run_eval():
        metrics, media = evaluate(domain, agent, cfg.eval_episodes, logger.media_episodes)
        write(phase="eval", env_steps=env_steps, success=metrics["success_rate"], throughput=metrics["throughput"])
        logger.log({f"evaluation/{k}": v for k, v in metrics.items()}, env_steps)
        if media and logger.cfg:
            caption = f"step {env_steps}: " + ", ".join("success" if m["success"] else "fail" for m in media)
            logger.video("eval_episodes/videos", episodes_video(media), caption, env_steps)
            logger.image("eval_episodes/reward_value_images", reward_value_image(media), caption, env_steps)

    run_eval()
    next_eval, stats, episodes, grad_steps = cfg.eval_every_env_steps, {}, cfg.warmup_episodes, 0
    start, steps0 = time.time(), env_steps
    while env_steps < cfg.max_env_steps:
        ret, n, prev = 0.0, 0, time.time()
        for t in episode(domain, agent):
            env_time = time.time() - prev
            buffer.add(t)
            env_steps += spec.chunk_len
            n += 1
            ret += t["r"]
            t_update = time.time()
            for j in range(cfg.utd):
                stats = agent.update(buffer.sample(cfg.batch_size, device), diag=j == cfg.utd - 1)
            grad_steps += cfg.utd
            now = time.time()
            logger.log({
                "counters/env_steps": env_steps, "counters/grad_steps": grad_steps,
                "counters/num_online_samples": buffer.n, "counters/num_online_trajs": episodes,
                "timing/SPS": (env_steps - steps0) / (now - start), "timing/total_time": now - t_start,
                "timing/update_time": now - t_update, "timing/env_time": env_time, **stats,
            }, env_steps)
            prev = time.time()
        episodes += 1
        write(phase="train", env_steps=env_steps, success=t["term"], ret=ret, secs=time.time() - start,
              critic_loss=stats["critic_training/critic_loss"], q=stats["critic_training/q"],
              alpha=stats["actor_training/temperature"], logp=-stats["actor_training/entropy"])
        logger.log({"exploration/episode_return": ret, "exploration/is_success": t["term"],
                    "exploration/episode_len": n * spec.chunk_len}, env_steps)
        if env_steps >= next_eval or env_steps >= cfg.max_env_steps:
            run_eval()
            next_eval += cfg.eval_every_env_steps
    logger.finish()
