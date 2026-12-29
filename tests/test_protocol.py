import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from aggregate import aggregate, metrics
from experiment import batch
from src.simulation import simulate


class ProtocolTests(unittest.TestCase):
    def test_completion_and_timing(self):
        config=dict(steps=5,goal_radius_m=.05,minimum_progress_fraction=.95)
        d=simulate("fixed","straight",5,3,.1,.05,997,backend="osqp")
        d["state"]=d["reference"].copy()
        self.assertEqual(metrics(d,config)["completed"],1)
        self.assertEqual(metrics(d,{**config,"steps":6})["completed"],0)
        d["state"][:]=d["state"][0]
        self.assertEqual(metrics(d,config)["completed"],0)
        self.assertTrue(np.all(d["compute_seconds"]>=d["optimization_seconds"]))

    def test_failed_and_unrecorded_episodes(self):
        config=dict(steps=1,dt=.1,horizon=1,backend="osqp",epsilon=.05,scenarios=["straight"],
                    controllers=["fixed","bayesian"],development_seeds=[997],bootstrap_seed=0,bootstrap_draws=10)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"batch"
            src=Path(tmp)/"config.json"
            src.write_text(json.dumps(config))
            with patch("experiment.CONFIG",src), patch("experiment.simulate",side_effect=RuntimeError("fixture")):
                batch("development",folder)
            log=folder/"episodes.csv"
            lines=log.read_text().splitlines()
            log.write_text("\n".join(lines[:2])+"\n")
            aggregate(folder)
            with (folder/"metrics.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual({r["status"] for r in rows},{"unrecorded","failed"})
            self.assertTrue(all(r["completed"]=="0" for r in rows))
