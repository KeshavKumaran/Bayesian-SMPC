"""Episode-level metrics and paired bootstrap summaries for one recorded cohort."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from src.references import CENTER, RADIUS


def metrics(data, cfg):
    state, ref, u = data["state"], data["reference"], data["u"]
    dt = float(data["dt"])
    delta = state-ref
    error = np.linalg.norm(delta[:,:2],axis=1)
    heading = np.arctan2(np.sin(delta[:,2]),np.cos(delta[:,2]))
    penetration = np.maximum(0,-data["clearance"])
    if str(data["scenario"])=="curved":
        radial = state[:,:2]-CENTER
        angle = np.unwrap(np.arctan2(radial[:,1],radial[:,0]))
        progress = RADIUS*(angle-angle[0])
    else:
        progress = state[:,0]-ref[0,0]
    full = len(u)==cfg["steps"]
    length = np.linalg.norm(np.diff(ref[:,:2],axis=0),axis=1).sum()
    goal = (np.linalg.norm(state[:,:2]-ref[-1,:2],axis=1)<=cfg["goal_radius_m"])
    reached = np.flatnonzero(goal & (progress>=cfg["minimum_progress_fraction"]*length))
    complete = bool(full and len(reached))
    result = dict(observed_steps=len(u),completed=int(complete),
        completion_s=float(data["time"][reached[0]]) if complete else np.nan,
        position_rmse_m=np.sqrt(np.mean(error**2)), heading_rmse_rad=np.sqrt(np.mean(heading**2)),
        max_error_m=error.max(),boundary_frequency=np.mean(penetration>0),
        any_boundary=int(penetration.max()>0),max_penetration_m=penetration.max(),
        min_clearance_m=data["clearance"].min(),progress_m=progress[-1],
        infeasible_frequency=np.mean(np.isin(data["status"],["infeasible","infeasible_inaccurate"])),
        fallback_frequency=data["fallback"].mean(),speed_violation_frequency=data["speed_violation"].mean(),
        yaw_rate_violation_frequency=data["yaw_rate_violation"].mean())
    effort = dt*(u**2).sum(axis=0)
    smoothness = (np.diff(u,axis=0,prepend=np.zeros((1,2)))**2).sum(axis=0)/dt
    result.update(linear_effort=effort[0],angular_effort=effort[1],
                  linear_slew=smoothness[0],angular_slew=smoothness[1])
    for field,short in [("optimization_seconds","optimization"),("compute_seconds","controller")]:
        result[short+"_median_ms"],result[short+"_p95_ms"]=np.percentile(data[field]*1000,[50,95])
    return result


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate(folder):
    cfg=json.loads((folder/"configuration.json").read_text())
    with (folder/"episodes.csv").open() as f:
        entries=list(csv.DictReader(f))
    if (folder/"plan.csv").exists():
        with (folder/"plan.csv").open() as stream:
            plan = list(csv.DictReader(stream))
        def identity(row):
            return tuple(row[k] for k in ("scenario","seed","controller","quality"))
        observed = {identity(row):row for row in entries}
        entries = [observed.get(identity(row),dict(**row,status="unrecorded",file="")) for row in plan]
    rows=[]
    for row in entries:
        values={"completed":0}
        if row["status"]=="ok":
            with np.load(folder/row["file"]) as data:
                values=metrics(data,cfg)
        rows.append({**row,**values})
    write_csv(folder/"metrics.csv",rows)
    keys=list(dict.fromkeys(k for row in rows for k in row if k not in entries[0]))
    rng=np.random.default_rng(cfg["bootstrap_seed"])
    comparisons=[]
    for scenario,quality in sorted({(r["scenario"],r["quality"]) for r in rows}):
        lookup={(r["controller"],r["seed"]):r for r in rows if (r["scenario"],r["quality"])==(scenario,quality)}
        seeds=sorted({s for _,s in lookup})
        for a,b in itertools.combinations(cfg["controllers"],2):
            for metric in keys:
                differences=[lookup.get((a,s),{}).get(metric,np.nan)-lookup.get((b,s),{}).get(metric,np.nan) for s in seeds]
                valid=np.asarray(differences)[np.isfinite(differences)]
                interval=[np.nan,np.nan]
                if len(valid)>1:
                    draws=rng.choice(valid,(cfg["bootstrap_draws"],len(valid))).mean(axis=1)
                    interval=np.percentile(draws,[2.5,97.5])
                comparisons.append(dict(scenario=scenario,quality=quality,a=a,b=b,metric=metric,
                    eligible_pairs=len(valid),attempted_seeds=len(seeds),mean_a_minus_b=valid.mean() if len(valid) else np.nan,
                    low=interval[0],high=interval[1]))
    write_csv(folder/"paired.csv",comparisons)
    summaries=[]
    for scenario,quality,controller in sorted({(r["scenario"],r["quality"],r["controller"]) for r in rows}):
        group=[r for r in rows if (r["scenario"],r["quality"],r["controller"])==(scenario,quality,controller)]
        for key in keys:
            values=np.asarray([r.get(key,np.nan) for r in group])
            valid=values[np.isfinite(values)]
            summaries.append(dict(scenario=scenario,quality=quality,controller=controller,metric=key,
                attempted=len(group),available=len(valid),mean=valid.mean() if len(valid) else np.nan))
    write_csv(folder/"summary.csv",summaries)


def sensitivity_pairs(folder, baseline):
    """Compare each degraded sensor level with the main run at the same seed."""
    cfg=json.loads((folder/"configuration.json").read_text())
    def read(directory):
        with (directory/"metrics.csv").open() as f:
            return list(csv.DictReader(f))
    reference={(r["scenario"],r["seed"],r["controller"]):r for r in read(baseline)}
    groups={}
    for row in read(folder):
        other=reference[(row["scenario"],row["seed"],row["controller"])]
        for metric in row.keys()-{"scenario","seed","controller","quality","file","status"}:
            key=(row["scenario"],row["controller"],row["quality"],metric)
            group=groups.setdefault(key,[])
            group.append(float(row[metric] or "nan")-float(other.get(metric) or "nan"))
    rng=np.random.default_rng(cfg["bootstrap_seed"])
    output=[]
    for (scenario,controller,quality,metric),values in sorted(groups.items()):
        valid=np.asarray(values)[np.isfinite(values)]
        ci=[np.nan,np.nan]
        if len(valid)>1:
            ci=np.percentile(rng.choice(valid,(cfg["bootstrap_draws"],len(valid))).mean(axis=1),[2.5,97.5])
        output.append(dict(scenario=scenario,controller=controller,quality=quality,metric=metric,
            planned=len(values),available=len(valid),mean_change=valid.mean() if len(valid) else np.nan,
            low=ci[0],high=ci[1]))
    write_csv(folder/"sensor_pairs.csv",output)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--baseline",type=Path)
    args=parser.parse_args()
    aggregate(args.folder)
    if args.baseline:
        sensitivity_pairs(args.folder,args.baseline)
