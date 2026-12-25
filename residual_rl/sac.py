import copy
import json
import math
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from residual_rl.demos import load_demos
from residual_rl.logger import Logger, episodes_video, reward_value_image

LATENT = 50


@dataclass
class Cfg:
    domain: str
    residual_scale: float
    utd: int
    seed: int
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
    # Critic input is (base chunk, unscaled residual) instead of the executed action.
    critic_on_residual: bool = False
    # Load task demonstrations into the replay buffer before online training.
    include_demo: bool = False
    demo_buffer: str = ""
    demo_n: int = -1
    demo_seed: int = 0
    # Use frozen visual features from the base policy instead of training a CNN.
    use_base_feat: bool = False
    # RL algorithm: "sac" or "td3".
    algo: str = "sac"
    expl_noise: float = 0.1
    target_noise: float = 0.2
    noise_clip: float = 0.5
    policy_delay: int = 2
    # Unscaled residual: action = base + residual, actor loss += beta * mean(residual^2).
    # Matches the DICE-RL residual regularizer. residual_scale is unused in this mode.
    residual_penalty: bool = False
    beta: float = 0.0
    # State-dependent residual gate: action = base + lambda(s) * tanh_residual.
    # lambda(s) is a scalar in (0, 1). residual_scale is unused in this mode.
    trainable_lambda: bool = False
    lambda_lr: float = 1.0e-4
    lambda_margin: float = 0.1
    lambda_temp: float = 1.0
    lambda_n_samples: int = 4
    # Residual decision length. 0 means the same as the base policy chunk.
    residual_chunk_len: int = 0
    # Residual input: base_action | base_action_phase | queue.
    residual_obs: str = "base_action"


def mlp(i, hidden, o):
    layers, c = [], i
    for h in hidden:
        layers += [nn.Linear(c, h), nn.LayerNorm(h), nn.ReLU()]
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


class FeatEncoder(nn.Module):
    def __init__(self, feat_dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(feat_dim, LATENT), nn.LayerNorm(LATENT), nn.Tanh())

    def forward(self, feat):
        return self.fc(feat)


class Actor(nn.Module):
    def __init__(self, spec, res_dim, base_dim, cfg, feat_dim=None):
        super().__init__()
        self.squash = not cfg.residual_penalty
        self.enc = (
            FeatEncoder(feat_dim)
            if feat_dim is not None
            else Encoder(spec.cameras * 3, spec.image_size, cfg.cnn_channels)
        )
        self.net = mlp(LATENT + spec.state_dim + base_dim, cfg.hidden_dims, 2 * res_dim)

    def forward(self, img, state, base, deterministic=False):
        mu, log_std = self.net(torch.cat([self.enc(img), state, base], -1)).chunk(2, -1)
        std = log_std.clamp(-5, 2).exp()
        x = mu if deterministic else mu + std * torch.randn_like(mu)
        logp = (-0.5 * ((x - mu) / std) ** 2 - std.log() - 0.5 * math.log(2 * math.pi)).sum(-1)
        if self.squash:
            logp -= (2 * (math.log(2) - x - F.softplus(-2 * x))).sum(-1)
            return torch.tanh(x), logp, mu, std
        return x, logp, mu, std


class DetActor(nn.Module):
    def __init__(self, spec, res_dim, base_dim, cfg, feat_dim=None):
        super().__init__()
        self.squash = not cfg.residual_penalty
        self.enc = (
            FeatEncoder(feat_dim)
            if feat_dim is not None
            else Encoder(spec.cameras * 3, spec.image_size, cfg.cnn_channels)
        )
        self.net = mlp(LATENT + spec.state_dim + base_dim, cfg.hidden_dims, res_dim)

    def forward(self, img, state, base):
        raw = self.net(torch.cat([self.enc(img), state, base], -1))
        return torch.tanh(raw) if self.squash else raw


class LambdaNet(nn.Module):
    """State-dependent residual gate. Outputs a scalar in (0, 1)."""

    def __init__(self, spec, res_dim, base_dim, cfg, feat_dim=None):
        super().__init__()
        self.enc = (
            FeatEncoder(feat_dim)
            if feat_dim is not None
            else Encoder(spec.cameras * 3, spec.image_size, cfg.cnn_channels)
        )
        self.net = mlp(LATENT + spec.state_dim + base_dim, cfg.hidden_dims, 1)
        # Start near 0.5 so early rollouts mix base and residual.
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, img, state, base):
        logit = self.net(torch.cat([self.enc(img), state, base], -1)).squeeze(-1)
        return torch.sigmoid(logit)


class Critic(nn.Module):
    def __init__(self, spec, res_dim, base_dim, cfg, feat_dim=None):
        super().__init__()
        action_dim = (base_dim + res_dim) if cfg.critic_on_residual else res_dim
        self.enc = (
            FeatEncoder(feat_dim)
            if feat_dim is not None
            else Encoder(spec.cameras * 3, spec.image_size, cfg.cnn_channels)
        )
        self.qs = nn.ModuleList(
            mlp(LATENT + spec.state_dim + action_dim, cfg.hidden_dims, 1) for _ in range(cfg.num_critics)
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
    def __init__(self, size, spec, res_dim, base_dim, feat_dim=None):
        z = lambda *shape, dt=np.float32: np.zeros((size, *shape), dt)
        self.feat_dim = feat_dim
        if feat_dim is not None:
            obs_fields = dict(feat=z(feat_dim), nfeat=z(feat_dim))
        else:
            ch, s = spec.cameras * 3, spec.image_size
            obs_fields = dict(img=z(ch, s, s, dt=np.uint8), nimg=z(ch, s, s, dt=np.uint8))
        self.d = dict(
            **obs_fields,
            state=z(spec.state_dim), nstate=z(spec.state_dim),
            base=z(base_dim), nbase=z(base_dim), u=z(res_dim), r=z(), term=z(),
        )
        self.size, self.n, self.i, self.dim = size, 0, 0, res_dim

    def add(self, t):
        u = np.zeros(self.dim, np.float32) if t["u"] is None else t["u"]
        if self.feat_dim is not None:
            obs_row = dict(feat=t["obs"]["feat"], nfeat=t["nobs"]["feat"])
        else:
            obs_row = dict(
                img=t["obs"]["image"].reshape(-1, *t["obs"]["image"].shape[2:]),
                nimg=t["nobs"]["image"].reshape(-1, *t["nobs"]["image"].shape[2:]),
            )
        row = dict(
            **obs_row,
            state=t["obs"]["state"], nstate=t["nobs"]["state"],
            base=t["base"].reshape(-1), nbase=t["nbase"].reshape(-1), u=u, r=t["r"], term=t["term"],
        )
        for k, v in row.items():
            self.d[k][self.i] = v
        self.i = (self.i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch_size, device):
        idx = np.random.randint(0, self.n, batch_size)
        return {k: torch.as_tensor(v[idx], device=device) for k, v in self.d.items()}


def sample_mixed(online_buf, demo_buf, batch_size, device):
    half = batch_size // 2
    b_on = online_buf.sample(batch_size - half, device)
    b_off = demo_buf.sample(half, device)
    return {k: torch.cat([b_on[k], b_off[k]], dim=0) for k in b_on}


class Agent:
    def __init__(self, spec, cfg, device, feat_dim=None):
        if cfg.algo not in ("sac", "td3"):
            raise ValueError(f"unknown algo {cfg.algo!r}, expected 'sac' or 'td3'")
        if cfg.residual_penalty and cfg.beta <= 0:
            raise ValueError("residual_penalty requires beta > 0")
        if cfg.trainable_lambda and cfg.residual_penalty:
            raise ValueError("trainable_lambda uses a tanh residual; disable residual_penalty")
        if cfg.trainable_lambda and cfg.lambda_temp <= 0:
            raise ValueError("lambda_temp must be > 0")
        if cfg.trainable_lambda and cfg.lambda_n_samples < 1:
            raise ValueError("lambda_n_samples must be >= 1")
        res_dim, base_dim = spec.residual_dim, spec.context_dim
        self.spec, self.cfg, self.device, self.feat_dim = spec, cfg, device, feat_dim
        self.res_dim, self.base_dim = res_dim, base_dim
        self.is_td3 = cfg.algo == "td3"
        if self.is_td3:
            self.actor = DetActor(spec, res_dim, base_dim, cfg, feat_dim=feat_dim).to(device)
            self.actor_t = copy.deepcopy(self.actor).requires_grad_(False)
        else:
            self.actor = Actor(spec, res_dim, base_dim, cfg, feat_dim=feat_dim).to(device)
            self.actor_t = None
        self.critic = Critic(spec, res_dim, base_dim, cfg, feat_dim=feat_dim).to(device)
        self.critic_t = copy.deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = torch.tensor(math.log(cfg.init_alpha), device=device, requires_grad=True)
        self.target_entropy = -0.5 * res_dim
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), cfg.critic_lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], cfg.alpha_lr)
        if cfg.trainable_lambda:
            self.lambda_net = LambdaNet(spec, res_dim, base_dim, cfg, feat_dim=feat_dim).to(device)
            self.lambda_t = copy.deepcopy(self.lambda_net).requires_grad_(False)
            self.lambda_opt = torch.optim.Adam(self.lambda_net.parameters(), cfg.lambda_lr)
        else:
            self.lambda_net = self.lambda_t = self.lambda_opt = None
        self.update_step = 0
        self._last_actor_loss = 0.0
        self._last_actor_gn = 0.0

    def save_checkpoint(self, path, env_steps):
        payload = {
            "env_steps": int(env_steps),
            "cfg": asdict(self.cfg),
            "feat_dim": self.feat_dim,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_t": self.critic_t.state_dict(),
            "update_step": self.update_step,
        }
        if self.actor_t is not None:
            payload["actor_t"] = self.actor_t.state_dict()
        if not self.is_td3:
            payload["log_alpha"] = self.log_alpha.detach().cpu()
        if self.lambda_net is not None:
            payload["lambda_net"] = self.lambda_net.state_dict()
            payload["lambda_t"] = self.lambda_t.state_dict()
        tmp = path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def residual_gain(self):
        if self.cfg.residual_penalty or self.cfg.trainable_lambda:
            return 1.0
        return self.cfg.residual_scale

    def gate(self, img, state, base, target=False):
        net = self.lambda_t if target else self.lambda_net
        return net(img, state, base)

    def gated_residual(self, img, state, base, u, target=False):
        if not self.cfg.trainable_lambda:
            return u
        return self.gate(img, state, base, target=target)[:, None] * u

    def executed_action(self, base, u):
        return (base + self.residual_gain() * u).clamp(-1.0, 1.0)

    def residual_penalty_term(self, u):
        if not self.cfg.residual_penalty:
            return u.new_zeros(())
        # DICE-RL uses mean squared residual, ||r||^2 / dim.
        return self.cfg.beta * (u ** 2).mean()

    def base_actions(self, base):
        """Current residual-sized base actions sit at the front of every context mode."""
        return base[..., : self.res_dim]

    def critic_features(self, base, u):
        if self.cfg.critic_on_residual:
            return torch.cat([base, u], -1)
        return self.executed_action(self.base_actions(base), u)

    def prep(self, obs, base):
        state = torch.as_tensor(obs["state"], device=self.device)[None]
        base = torch.as_tensor(base, device=self.device).reshape(1, -1)
        if self.feat_dim is not None:
            feat = torch.as_tensor(obs["feat"], device=self.device)[None]
            return feat, state, base
        img = torch.as_tensor(obs["image"], device=self.device).reshape(1, -1, *obs["image"].shape[2:])
        return img.float() / 255 - 0.5, state, base

    @torch.no_grad()
    def act(self, obs, base, deterministic=False):
        img, state, b = self.prep(obs, base)
        if self.is_td3:
            u = self.actor(img, state, b)[0]
            if not deterministic and self.cfg.expl_noise > 0:
                u = u + self.cfg.expl_noise * torch.randn_like(u)
                if not self.cfg.residual_penalty:
                    u = u.clamp(-1.0, 1.0)
        else:
            u = self.actor(img, state, b, deterministic)[0][0]
        if self.cfg.trainable_lambda:
            # Buffer stores the executed residual lambda(s) * u.
            u = u * self.gate(img, state, b)[0]
        return u.cpu().numpy()

    @torch.no_grad()
    def execute(self, base_slice, u):
        b = torch.as_tensor(base_slice, device=self.device).reshape(1, -1)
        a = self.executed_action(b, torch.as_tensor(u, device=self.device)[None])
        return a.reshape(base_slice.shape).cpu().numpy()

    @torch.no_grad()
    def q_values(self, transitions):
        """Critic values (chunks, num_critics) of the chunks that were executed."""
        out = []
        for t in transitions:
            img, state, base = self.prep(t["obs"], t["base"])
            u = torch.as_tensor(t["u"], device=self.device)[None]
            out.append(self.critic(img, state, self.critic_features(base, u))[:, 0].cpu().numpy())
        return np.stack(out)

    def _update_td3(self, b, img, nimg, diag=False):
        cfg = self.cfg
        self.update_step += 1

        with torch.no_grad():
            nu = self.actor_t(nimg, b["nstate"], b["nbase"])
            noise = (torch.randn_like(nu) * cfg.target_noise).clamp(-cfg.noise_clip, cfg.noise_clip)
            nu = nu + noise
            if not cfg.residual_penalty:
                nu = nu.clamp(-1.0, 1.0)
            nu = self.gated_residual(nimg, b["nstate"], b["nbase"], nu, target=True)
            nq = self.critic_t(nimg, b["nstate"], self.critic_features(b["nbase"], nu)).min(0).values
            y = b["r"] + cfg.gamma * (1 - b["term"]) * nq
        q = self.critic(img, b["state"], self.critic_features(b["base"], b["u"]))
        critic_loss = ((q - y) ** 2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        if diag:
            critic_gn = nn.utils.clip_grad_norm_(self.critic.parameters(), float("inf"))
        self.critic_opt.step()

        lambda_stats = self.update_lambda(img, b) if cfg.trainable_lambda else {}

        actor_updated = self.update_step % cfg.policy_delay == 0
        if actor_updated:
            u = self.actor(img, b["state"], b["base"])
            # Residual actor is trained as if the residual will be applied in full.
            qpi = self.critic(img, b["state"], self.critic_features(b["base"], u), detach_enc=True).min(0).values
            penalty_term = self.residual_penalty_term(u)
            actor_loss = (-qpi).mean() + penalty_term
            self.actor_opt.zero_grad()
            actor_loss.backward()
            actor_gn = nn.utils.clip_grad_norm_(self.actor.parameters(), float("inf")) if diag else 0.0
            self.actor_opt.step()
            self._last_actor_loss = float(actor_loss.detach())
            if diag:
                self._last_actor_gn = float(actor_gn)
            with torch.no_grad():
                for p, pt in zip(self.actor.parameters(), self.actor_t.parameters()):
                    pt.lerp_(p, cfg.tau)

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_t.parameters()):
                pt.lerp_(p, cfg.tau)
            if cfg.trainable_lambda:
                for p, pt in zip(self.lambda_net.parameters(), self.lambda_t.parameters()):
                    pt.lerp_(p, cfg.tau)
        if not diag:
            return None

        with torch.no_grad():
            if not actor_updated:
                u = self.actor(img, b["state"], b["base"])
            resid = self.gated_residual(img, b["state"], b["base"], u)
            rn = resid.norm(dim=-1)
            stats = {
                "critic_training/critic_loss": critic_loss.detach(),
                "critic_training/critic_grad_norm": critic_gn,
                "critic_training/q": q.mean().detach(),
                "critic_training/target_q": y.mean(),
                "critic_training/target_minq_term": nq.mean(),
                "critic_training/target_entropy_term": 0.0,
                "critic_training/next_actions_mean": nu.mean(),
                "critic_training/next_actions_std": nu.std(),
                "critic_training/next_actions_min": nu.min(),
                "critic_training/next_actions_max": nu.max(),
                "actor_training/actor_loss": self._last_actor_loss,
                "actor_training/actor_entropy_term": 0.0,
                "actor_training/actor_critic_term": self._last_actor_loss,
                "actor_training/residual_penalty_term": float(self.residual_penalty_term(u).detach()),
                "actor_training/actor_grad_norm": self._last_actor_gn,
                "actor_training/entropy": 0.0,
                "actor_training/temperature": 0.0,
                "actor_training/mean_pi_norm": u.norm(dim=-1).mean(),
                "actor_training/mean_pi_avg": u.mean(),
                "actor_training/mean_pi_max": u.max(),
                "actor_training/mean_pi_min": u.min(),
                "residual/l1_magnitude": resid.abs().sum(-1).mean(),
                "residual/l2_magnitude": rn.mean(),
                "residual/to_base_ratio": (rn / self.base_actions(b["base"]).norm(dim=-1).clamp_min(1e-8)).mean(),
                **lambda_stats,
            }
        return {k: float(v) for k, v in stats.items()}

    def update(self, b, diag=False):
        """One SAC or TD3 step. With diag=True also returns the namespaced training metrics (else None)."""
        cfg = self.cfg
        if self.feat_dim is not None:
            img, nimg = b["feat"], b["nfeat"]
        else:
            img = random_shift(b["img"].float() / 255 - 0.5)
            nimg = random_shift(b["nimg"].float() / 255 - 0.5)
        if self.is_td3:
            return self._update_td3(b, img, nimg, diag=diag)
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            nu, nlogp, _, _ = self.actor(nimg, b["nstate"], b["nbase"])
            nu = self.gated_residual(nimg, b["nstate"], b["nbase"], nu, target=True)
            nq = self.critic_t(nimg, b["nstate"], self.critic_features(b["nbase"], nu)).min(0).values
            bonus = -alpha * nlogp
            y = b["r"] + cfg.gamma * (1 - b["term"]) * (nq + bonus)
        q = self.critic(img, b["state"], self.critic_features(b["base"], b["u"]))
        critic_loss = ((q - y) ** 2).mean()
        self.critic_opt.zero_grad()
        critic_loss.backward()
        if diag:
            critic_gn = nn.utils.clip_grad_norm_(self.critic.parameters(), float("inf"))
        self.critic_opt.step()

        lambda_stats = self.update_lambda(img, b) if cfg.trainable_lambda else {}

        u, logp, mu, std = self.actor(img, b["state"], b["base"])
        # Residual actor is trained as if the residual will be applied in full.
        qpi = self.critic(img, b["state"], self.critic_features(b["base"], u), detach_enc=True).min(0).values
        entropy_term, critic_term = (alpha * logp).mean(), (-qpi).mean()
        penalty_term = self.residual_penalty_term(u)
        actor_loss = entropy_term + critic_term + penalty_term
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
            if cfg.trainable_lambda:
                for p, pt in zip(self.lambda_net.parameters(), self.lambda_t.parameters()):
                    pt.lerp_(p, cfg.tau)
        if not diag:
            return None

        with torch.no_grad():
            entropy = -logp.mean()
            executed = self.gated_residual(img, b["state"], b["base"], u)
            rn = executed.norm(dim=-1)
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
                "actor_training/residual_penalty_term": penalty_term.detach(),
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
                "residual/l1_magnitude": executed.abs().sum(-1).mean(),
                "residual/l2_magnitude": rn.mean(),
                "residual/to_base_ratio": (rn / self.base_actions(b["base"]).norm(dim=-1).clamp_min(1e-8)).mean(),
                **lambda_stats,
            }
        return {k: float(v) for k, v in stats.items()}

    def _sample_residual(self, img, state, base, noisy=False):
        if self.is_td3:
            u = self.actor(img, state, base)
            if noisy:
                u = (u + self.cfg.expl_noise * torch.randn_like(u)).clamp(-1.0, 1.0)
            return u
        u, _, _, _ = self.actor(img, state, base, deterministic=not noisy)
        return u

    def update_lambda(self, img, b):
        """Train lambda(s) from whether a full residual beats the base action in Q.

        Sample residual actions, score Q(s, base + residual) against Q(s, base),
        and regress lambda onto a soft target that is high only when the residual
        advantage exceeds lambda_margin.
        """
        cfg = self.cfg
        with torch.no_grad():
            zero = torch.zeros_like(b["u"])
            q_base = self.critic(img, b["state"], self.critic_features(b["base"], zero)).min(0).values
            q_res = []
            for k in range(cfg.lambda_n_samples):
                u = self._sample_residual(img, b["state"], b["base"], noisy=(k > 0))
                q_res.append(
                    self.critic(img, b["state"], self.critic_features(b["base"], u)).min(0).values
                )
            q_res = torch.stack(q_res).mean(0)
            adv = q_res - q_base
            target = torch.sigmoid((adv - cfg.lambda_margin) / cfg.lambda_temp)
        lam = self.gate(img, b["state"], b["base"]).clamp(1e-6, 1.0 - 1e-6)
        loss = F.binary_cross_entropy(lam, target)
        self.lambda_opt.zero_grad()
        loss.backward()
        self.lambda_opt.step()
        stats = {
            "lambda/loss": float(loss.detach()),
            "lambda/mean": float(lam.mean().detach()),
            "lambda/min": float(lam.min().detach()),
            "lambda/max": float(lam.max().detach()),
            "lambda/target": float(target.mean()),
            "lambda/advantage": float(adv.mean()),
            "lambda/q_base": float(q_base.mean()),
            "lambda/q_residual": float(q_res.mean()),
            "lambda/frac_help": float((adv > cfg.lambda_margin).float().mean()),
        }
        return stats


def _query_base(domain, raw, use_base_feat):
    if use_base_feat:
        chunk, feat = domain.base_chunk_with_feat(raw)
        return chunk, feat
    return domain.base_chunk(raw), None


def _latest_feat(domain, raw, fallback):
    if hasattr(domain.policy, "chunk_with_feat"):
        _, feat = domain.base_chunk_with_feat(raw)
        return feat
    return fallback


def _rl_obs(domain, raw, feat=None):
    if feat is not None:
        return {"feat": feat, "state": np.asarray(raw["observation.state"], np.float32)}
    return domain.rl_obs(raw)


def episode(domain, agent=None, deterministic=False, frames=None, use_base_feat=False):
    """Roll out the frozen base plan and apply a residual every residual_chunk_len steps.

    The base policy is queried every base_chunk_len env steps. The residual sees the
    latest observation plus the configured base-action context. Transitions are stored
    at residual decision frequency. At a base-chunk boundary the next base plan is
    generated before the next augmented state is built.
    """
    raw = domain.reset()
    base_chunk, feat = _query_base(domain, raw, use_base_feat)
    idx = 0
    if use_base_feat:
        feat = _latest_feat(domain, raw, feat)
    obs = _rl_obs(domain, raw, feat if use_base_feat else None)
    base = domain.residual_context(base_chunk, idx)
    spec = domain.spec()
    zero_base = np.zeros(spec.context_dim, np.float32)
    while True:
        base_slice = domain.base_slice(base_chunk, idx)
        u = None if agent is None else agent.act(obs, base, deterministic)
        action = base_slice if u is None else agent.execute(base_slice, u)
        raw, success, truncated = domain.step_chunk(action, frames)
        done = success or truncated
        next_idx = idx + domain.residual_chunk_len
        if not done and next_idx >= domain.base_chunk_len:
            base_chunk, feat = _query_base(domain, raw, use_base_feat)
            next_idx = 0
        if use_base_feat and not done:
            feat = _latest_feat(domain, raw, feat)
        if done:
            nobs = _rl_obs(domain, raw, feat if use_base_feat else None)
            nbase = zero_base
        else:
            nobs = _rl_obs(domain, raw, feat if use_base_feat else None)
            nbase = domain.residual_context(base_chunk, next_idx)
        # Timeouts end the episode. Bootstrapping them treats the -1 reward as continuing forever.
        yield dict(obs=obs, base=base, u=u, r=0.0 if success else -1.0, term=float(done),
                   success=float(success), nobs=nobs, nbase=nbase)
        if done:
            return
        obs, base, idx = nobs, nbase, next_idx


def evaluate(domain, agent, episodes, record=0, use_base_feat=False):
    """Deterministic rollouts. Returns metrics, and media for the first `record` episodes."""
    wins, lengths, returns, win_lengths, media = 0, [], [], [], []
    for k in range(episodes):
        frames = [] if k < record else None
        ts = list(episode(domain, agent, deterministic=True, frames=frames, use_base_feat=use_base_feat))
        win = ts[-1]["success"] > 0
        lengths.append(len(ts) * domain.residual_chunk_len)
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


def train(domain, cfg, logger=None):
    logger = logger or Logger()
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = domain.spec()
    res_dim, base_dim = spec.residual_dim, spec.context_dim
    os.makedirs(cfg.out_dir, exist_ok=True)
    log = open(os.path.join(cfg.out_dir, "log.jsonl"), "a")
    t_start = time.time()

    def write(**kw):
        log.write(json.dumps(kw) + "\n")
        log.flush()
        print(kw, flush=True)

    domain.load_policy()
    write(phase="start", chunk_len=spec.chunk_len, base_chunk_len=domain.base_chunk_len,
          residual_obs=domain.residual_obs, actor_dim=res_dim, base_dim=base_dim)
    # Base policy, before any residual or warmup, so the curve has a point at step 0.
    base_metrics, _ = evaluate(domain, None, cfg.eval_episodes, 0, use_base_feat=cfg.use_base_feat)
    write(phase="eval", env_steps=0, success=base_metrics["success_rate"], throughput=base_metrics["throughput"],
          policy="base")
    logger.log({f"evaluation/{k}": v for k, v in base_metrics.items()}, 0)
    warmup = [t for _ in range(cfg.warmup_episodes) for t in episode(domain, use_base_feat=cfg.use_base_feat)]
    feat_dim = int(warmup[0]["obs"]["feat"].shape[0]) if cfg.use_base_feat else None
    env_steps = len(warmup) * spec.chunk_len
    write(phase="warmup", env_steps=env_steps, chunks=len(warmup), actor_dim=res_dim,
          **({"feat_dim": feat_dim} if feat_dim is not None else {}))

    agent = Agent(spec, cfg, device, feat_dim=feat_dim)
    logger.config(dict(chunk_dim=res_dim, actor_dim=res_dim, base_dim=base_dim,
                       target_entropy=agent.target_entropy,
                       **({"feat_dim": feat_dim} if feat_dim is not None else {})))
    buffer = Buffer(cfg.buffer_size, spec, res_dim, base_dim, feat_dim=feat_dim)
    for t in warmup:
        buffer.add(t)
    demo_buffer = None
    if cfg.include_demo:
        if not cfg.demo_buffer:
            raise ValueError("include_demo is set but demo_buffer is empty")
        demo_transitions = load_demos(
            domain, cfg.demo_buffer, cfg.residual_scale, cfg.demo_n, cfg.demo_seed,
            use_base_feat=cfg.use_base_feat, residual_penalty=cfg.residual_penalty,
            trainable_lambda=cfg.trainable_lambda,
        )
        if not demo_transitions:
            raise ValueError(f"no demo transitions loaded from {cfg.demo_buffer}")
        demo_buffer = Buffer(len(demo_transitions), spec, res_dim, base_dim, feat_dim=feat_dim)
        for t in demo_transitions:
            demo_buffer.add(t)
        write(phase="demos", transitions=demo_buffer.n, n_demos=cfg.demo_n, buffer=cfg.demo_buffer)

    def run_eval():
        metrics, media = evaluate(domain, agent, cfg.eval_episodes, logger.media_episodes,
                                  use_base_feat=cfg.use_base_feat)
        write(phase="eval", env_steps=env_steps, success=metrics["success_rate"], throughput=metrics["throughput"])
        logger.log({f"evaluation/{k}": v for k, v in metrics.items()}, env_steps)
        if media and logger.cfg:
            caption = f"step {env_steps}: " + ", ".join("success" if m["success"] else "fail" for m in media)
            logger.video("eval_episodes/videos", episodes_video(media), caption, env_steps)
            logger.image("eval_episodes/reward_value_images", reward_value_image(media), caption, env_steps)
        ckpt_dir = os.path.join(cfg.out_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)
        agent.save_checkpoint(os.path.join(ckpt_dir, f"step_{env_steps}.pt"), env_steps)
        agent.save_checkpoint(os.path.join(ckpt_dir, "latest.pt"), env_steps)
        write(phase="checkpoint", env_steps=env_steps, path=os.path.join(ckpt_dir, "latest.pt"))

    run_eval()
    next_eval, stats, episodes, grad_steps = cfg.eval_every_env_steps, {}, cfg.warmup_episodes, 0
    start, steps0 = time.time(), env_steps
    while env_steps < cfg.max_env_steps:
        ret, n, prev = 0.0, 0, time.time()
        for t in episode(domain, agent, use_base_feat=cfg.use_base_feat):
            env_time = time.time() - prev
            buffer.add(t)
            env_steps += spec.chunk_len
            n += 1
            ret += t["r"]
            t_update = time.time()
            for j in range(cfg.utd):
                batch = (
                    sample_mixed(buffer, demo_buffer, cfg.batch_size, device)
                    if demo_buffer is not None
                    else buffer.sample(cfg.batch_size, device)
                )
                stats = agent.update(batch, diag=j == cfg.utd - 1)
            grad_steps += cfg.utd
            now = time.time()
            logger.log({
                "counters/env_steps": env_steps, "counters/grad_steps": grad_steps,
                "counters/num_online_samples": buffer.n,
                "counters/num_offline_samples": demo_buffer.n if demo_buffer is not None else 0,
                "counters/num_online_trajs": episodes,
                "timing/SPS": (env_steps - steps0) / (now - start), "timing/total_time": now - t_start,
                "timing/update_time": now - t_update, "timing/env_time": env_time, **stats,
            }, env_steps)
            prev = time.time()
        episodes += 1
        write(phase="train", env_steps=env_steps, success=t["success"], ret=ret, secs=time.time() - start,
              critic_loss=stats["critic_training/critic_loss"], q=stats["critic_training/q"],
              alpha=stats["actor_training/temperature"], logp=-stats["actor_training/entropy"])
        logger.log({"exploration/episode_return": ret, "exploration/is_success": t["success"],
                    "exploration/episode_len": n * domain.residual_chunk_len}, env_steps)
        if env_steps >= next_eval or env_steps >= cfg.max_env_steps:
            run_eval()
            next_eval += cfg.eval_every_env_steps
    logger.finish()
