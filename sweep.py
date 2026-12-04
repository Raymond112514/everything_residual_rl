import argparse
import itertools
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import CONFIG, run


def cells(config, domain=None):
    s = config["swept"]
    keys = ("domain", "map", "residual_scale", "utd", "seed")
    domains = [domain] if domain else config["domains"]
    grid = itertools.product(domains, config["maps"], s["residual_scale"], s["utd"], s["seed"])
    return [dict(zip(keys, v)) for v in grid]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--domain", help="only this domain; indices count within it")
    p.add_argument("--run", type=int, help="run the cell with this index")
    a = p.parse_args()
    config = yaml.safe_load(open(a.config))
    grid = cells(config, a.domain)
    if a.run is None:
        for i, c in enumerate(grid):
            print(i, c)
        print(len(grid), "cells")
    else:
        run(config, grid[a.run])
