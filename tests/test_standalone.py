"""Check the main experiment inputs without Git, R, or MIMIC data."""

import csv
import unittest

import numpy as np

from experiments.run_synthetic import generate_data
from experiments.settings import PROJECT_ROOT, load_config, load_hyperparameters


class StandaloneTests(unittest.TestCase):
    def test_all_main_experiment_settings_resolve_locally(self):
        for dataset in ("sim", "mimic"):
            for treatment in (1, 2, 3):
                for method in ("deepace", "deepace_tar"):
                    with self.subTest(dataset=dataset, treatment=treatment, method=method):
                        config = load_config(dataset, treatment, method)
                        self.assertEqual(config["treat"], treatment)
                        for settings in load_hyperparameters(dataset, config):
                            self.assertGreater(settings["batch_size"], 0)

    def test_synthetic_matches_archived_first_repetition(self):
        for treatment in (1, 2, 3):
            with self.subTest(treatment=treatment):
                config = load_config("sim", treatment, "deepace_tar")
                archive = PROJECT_ROOT / "results" / f"synthetic_deepace_tar_treat{treatment}_rep5.csv"
                with archive.open(encoding="utf-8", newline="") as stream:
                    expected = float(next(csv.DictReader(stream))["true_ace"])
                np.random.seed(config["seed"])
                trajectories, ace, *_ = generate_data(config)
                self.assertEqual(trajectories.shape[:2], (config["n"], config["T"]))
                self.assertAlmostEqual(ace, expected, places=12)


if __name__ == "__main__":
    unittest.main()
