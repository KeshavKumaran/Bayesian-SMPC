import argparse
import json
from pathlib import Path
import numpy as np
from src.simulation import simulate

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", choices=["deterministic","fixed","bayesian"], required=True)
    parser.add_argument("--scenario", choices=["straight","curved"], required=True)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/default.json")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--out", type=Path, default=ROOT/"results")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--animate", action="store_true")
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8-sig"))
    for name in ["steps","seed"]:
        if getattr(args,name) is not None:
            settings[name] = getattr(args,name)
    data = simulate(args.controller,args.scenario,**settings)
    args.out.mkdir(parents=True,exist_ok=True)
    stem = args.out/f"{args.controller}_{args.scenario}_{settings['seed']}"
    np.savez_compressed(stem.with_suffix(".npz"), **data)
    if args.plot or args.animate:
        import matplotlib
        matplotlib.use("Agg")
        from src.visualisation import plot, animate
        if args.plot:
            plot(data,stem.with_suffix(".png"))
        if args.animate:
            animate(data,stem.with_suffix(".gif"))
    print(stem.with_suffix(".npz"), "fallback steps", data["fallback"].sum())


if __name__ == "__main__":
    main()
