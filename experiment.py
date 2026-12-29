"""Run one prespecified cohort into a new directory and retain episode failures."""
import argparse
import csv
import hashlib
import itertools
from importlib.metadata import version
import platform
import json
import traceback
from pathlib import Path

import numpy as np

from src.simulation import simulate

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs/evaluation.json"


def fingerprint(name):
    return hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def batch(cohort, out):
    cfg = json.loads(CONFIG.read_text())
    if cohort != "development":
        manifest = json.loads((ROOT / "configs/freeze.json").read_text())
        for name, expected in manifest.items():
            if fingerprint(name) != expected:
                raise ValueError(f"Frozen file changed: {name}")
        installed = {name: version(name) for name in cfg["packages"]}
        if installed != cfg["packages"] or platform.python_version() != cfg["python"]:
            raise ValueError(f"Frozen runtime differs: {platform.python_version()}, {installed}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "configuration.json").write_text(json.dumps(cfg, indent=2))
    settings = {k: cfg[k] for k in ("steps","dt","horizon","backend","epsilon")}
    qualities = cfg["sensitivity_quality"] if cohort == "sensitivity" else [1.]
    fields = ["scenario","seed","controller","quality","status","file"]
    plan = []
    for scenario in cfg["scenarios"]:
        seeds = cfg["development_seeds"] if cohort == "development" else cfg["evaluation_seeds"][scenario]
        for seed, quality in itertools.product(seeds, qualities):
            controllers = cfg["controllers"]
            order = seed % len(controllers)
            for controller in controllers[order:] + controllers[:order]:
                plan.append(dict(scenario=scenario,seed=seed,controller=controller,quality=quality))
    with (out/"plan.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields[:4])
        writer.writeheader()
        writer.writerows(plan)
    with (out/"episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for episode in plan:
            scenario,seed,controller,quality = [episode[k] for k in fields[:4]]
            stem = f"{scenario}_{seed}_{quality}_{controller}"
            try:
                data = simulate(controller,scenario,seed=seed,sensor_quality=quality,**settings)
                path = out/(stem+".npz")
                np.savez_compressed(path, **data)
                status = "ok"
            except Exception:
                path = out/(stem+".error.txt")
                path.write_text(traceback.format_exc())
                status = "failed"
            writer.writerow(dict(scenario=scenario,seed=seed,controller=controller,
                                 quality=quality,status=status,file=path.name))
            stream.flush()
            print(stem, status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=["development","main","sensitivity"])
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    batch(args.cohort,args.out)
