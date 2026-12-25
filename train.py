import argparse
import os
import re
import sys
from dataclasses import asdict

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from residual_rl import sac
from residual_rl.domain import make_domain, task_name
from residual_rl.logger import Logger

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "sweep.yaml")
_ENV_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|\$([A-Za-z_][A-Za-z0-9_]*)")


def load_config(path):
    """Load a yaml config. ${VAR} and ${VAR:-default} expand from the environment.

    configs/paths.env next to the yaml fills any variable that is not already set,
    so machine-specific checkpoint and output paths stay out of the repo.
    """
    env_file = os.path.join(os.path.dirname(os.path.abspath(path)), "paths.env")
    if os.path.isfile(env_file):
        for line in open(env_file):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))

    def expand(obj):
        if isinstance(obj, str):
            def repl(match):
                name = match.group(1) or match.group(3)
                default = match.group(2)
                if os.environ.get(name, "") != "":
                    return os.environ[name]
                if default is not None:
                    return default
                raise KeyError(f"{path} references ${{{name}}} and it is unset; set it or add it to configs/paths.env")
            return _ENV_VAR.sub(repl, obj)
        if isinstance(obj, dict):
            return {key: expand(value) for key, value in obj.items()}
        if isinstance(obj, list):
            return [expand(value) for value in obj]
        return obj

    return expand(yaml.safe_load(open(path)))


def eval_base(config, cell):
    """Step-0 rollout of the frozen base policy. No residual, no warmup."""
    import json

    fixed = dict(config["fixed"])
    image_size = fixed.pop("image_size")
    entry = config["domains"][cell["domain"]]
    label = task_name(entry)
    domain = make_domain(entry, image_size=image_size, seed=cell["seed"], **_residual_kwargs(fixed, entry))
    out_dir = os.path.join(config["out_root"], cell["domain"], f"base_seed{cell['seed']}")
    os.makedirs(out_dir, exist_ok=True)
    logger = Logger(config.get("wandb"), name=f"{label}_base_seed{cell['seed']}", group=label,
                    out_dir=out_dir, tags=[label, "step0"],
                    config={"task_name": label, "seed": cell["seed"], "policy": "base",
                            "eval_episodes": fixed["eval_episodes"], "domain": cell["domain"]})
    domain.load_policy()
    metrics, _ = sac.evaluate(domain, None, fixed["eval_episodes"], 0)
    record = {"task_name": label, "seed": cell["seed"], "env_steps": 0, "policy": "base", **metrics}
    with open(os.path.join(out_dir, "step0.json"), "w") as handle:
        json.dump(record, handle, indent=2)
    print(json.dumps(record), flush=True)
    logger.log({f"evaluation/{k}": v for k, v in metrics.items()}, 0)
    logger.finish()
    return record


def _residual_kwargs(fixed, entry):
    """Resolve residual decision length and observation mode.

    residual_chunk_len 0 or missing means the residual uses the base chunk.
    Split-chunk runs default to observation + current base action + phase.
    """
    base_len = int(entry["chunk_len"])
    res_len = int(fixed.get("residual_chunk_len") or entry.get("residual_chunk_len") or 0) or base_len
    if "residual_obs" in fixed and fixed["residual_obs"]:
        residual_obs = fixed["residual_obs"]
    elif entry.get("residual_obs"):
        residual_obs = entry["residual_obs"]
    elif res_len != base_len:
        residual_obs = "base_action_phase"
    else:
        residual_obs = "base_action"
    return dict(residual_chunk_len=res_len, residual_obs=residual_obs)


def run(config, cell, overrides=None):
    fixed = {**config["fixed"], **(overrides or {})}
    if os.environ.get("RRL_INCLUDE_DEMO", "").strip().lower() in ("1", "true", "yes"):
        fixed["include_demo"] = True
    image_size = fixed.pop("image_size")
    algo = fixed.get("algo", "sac")
    prefix = "" if algo == "sac" else f"{algo}_"
    if fixed.get("residual_penalty"):
        name = f"{prefix}beta{fixed.get('beta', 0.0)}_utd{cell['utd']}_seed{cell['seed']}"
    elif fixed.get("trainable_lambda"):
        temp = fixed.get("lambda_temp", 1.0)
        name = f"{prefix}lam_t{temp}_utd{cell['utd']}_seed{cell['seed']}"
    else:
        name = f"{prefix}rs{cell['residual_scale']}_utd{cell['utd']}_seed{cell['seed']}"
    entry = config["domains"][cell["domain"]]
    residual = _residual_kwargs(fixed, entry)
    fixed["residual_chunk_len"] = residual["residual_chunk_len"]
    fixed["residual_obs"] = residual["residual_obs"]
    cfg = sac.Cfg(**fixed, **cell, out_dir=os.path.join(config["out_root"], cell["domain"], name))
    domain = make_domain(entry, image_size=image_size, seed=cell["seed"], **residual)
    os.makedirs(cfg.out_dir, exist_ok=True)
    if cfg.include_demo:
        cfg.demo_buffer = entry.get("demo_buffer", "")
        n = os.environ.get("RRL_N_DEMOS", "").strip()
        cfg.demo_n = int(n) if n else -1
    label = task_name(entry)
    if cfg.critic_on_residual:
        label = f"{label}_critic_residual"
    if cfg.include_demo:
        label = f"{label}_include_demo"
    if cfg.use_base_feat:
        label = f"{label}_base_feat"
    if cfg.algo != "sac":
        label = f"{label}_{cfg.algo}"
    if cfg.residual_penalty:
        # wandb tags are capped at 64 characters.
        label = f"{label}_beta"
    if cfg.trainable_lambda:
        # wandb tags are capped at 64 characters.
        label = f"{label}_lam"
    if domain.residual_chunk_len != domain.base_chunk_len:
        label = f"{label}_r{domain.residual_chunk_len}"
    elif domain.chunk_len == 1:
        label = f"{label}_step"
    if domain.residual_obs != "base_action":
        label = f"{label}_{domain.residual_obs}"
    tag = os.environ.get("RRL_TAG", "").strip()
    if tag:
        # wandb tags are capped at 64 characters.
        label = f"{label}_{tag}"
    n_demos = os.environ.get("RRL_N_DEMOS", "").strip()
    pose = {key: os.environ.get(key, "").strip() for key in ("RRL_SQUARE_X", "RRL_SQUARE_Y", "RRL_SQUARE_YAW")}
    logger = Logger(config.get("wandb"), name=name, group=label, out_dir=cfg.out_dir, tags=[label],
                    config={**asdict(cfg), "image_size": image_size, "chunk_len": domain.base_chunk_len,
                            "residual_chunk_len": domain.residual_chunk_len, "residual_obs": domain.residual_obs,
                            "base_policy": entry["policy"]["name"],
                            "task_name": label, "n_demos": int(n_demos) if n_demos else None,
                            **({k.lower(): float(v) for k, v in pose.items()} if all(pose.values()) else {})})
    sac.train(domain, cfg, logger)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--domain", required=True)
    p.add_argument("--residual_scale", type=float, required=True)
    p.add_argument("--utd", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p.add_argument("--eval-base", action="store_true", help="Evaluate the base policy at step 0 and exit")
    a = p.parse_args()
    overrides = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in a.set)}
    cell = dict(domain=a.domain, residual_scale=a.residual_scale, utd=a.utd, seed=a.seed)
    config = load_config(a.config)
    if a.eval_base:
        eval_base(config, cell)
    else:
        run(config, cell, overrides)
