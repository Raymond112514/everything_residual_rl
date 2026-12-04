import argparse
import os
import sys
from dataclasses import asdict

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from residual_rl import sac
from residual_rl.action_map import make_action_map
from residual_rl.domain import make_domain
from residual_rl.logger import Logger

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "sweep.yaml")


def run(config, cell, overrides=None):
    fixed = {**config["fixed"], **(overrides or {})}
    image_size = fixed.pop("image_size")
    name = f"{cell['map']}_rs{cell['residual_scale']}_utd{cell['utd']}_seed{cell['seed']}"
    cfg = sac.Cfg(**fixed, **cell, out_dir=os.path.join(config["out_root"], cell["domain"], name))
    entry = config["domains"][cell["domain"]]
    domain = make_domain(entry, image_size=image_size, seed=cell["seed"])
    spec = domain.spec()
    amap = make_action_map(cell["map"], spec.chunk_len * spec.action_dim, cfg.pca_k)
    os.makedirs(cfg.out_dir, exist_ok=True)
    logger = Logger(config.get("wandb"), name=name, group=cell["domain"], out_dir=cfg.out_dir,
                    config={**asdict(cfg), "image_size": image_size, "base_policy": entry["policy"]["name"]})
    sac.train(domain, amap, cfg, logger)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--domain", required=True)
    p.add_argument("--map", required=True, choices=["identity", "pca"])
    p.add_argument("--residual_scale", type=float, required=True)
    p.add_argument("--utd", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    a = p.parse_args()
    overrides = {k: yaml.safe_load(v) for k, v in (kv.split("=", 1) for kv in a.set)}
    cell = dict(domain=a.domain, map=a.map, residual_scale=a.residual_scale, utd=a.utd, seed=a.seed)
    run(yaml.safe_load(open(a.config)), cell, overrides)
