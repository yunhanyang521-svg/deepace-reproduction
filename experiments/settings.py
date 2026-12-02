"""Paths and settings shared by the two DeepACE experiment runners."""

from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MIMIC_DATA = PROJECT_ROOT / "datasets" / "mimic" / "all_hourly_data.h5"
RESULT_DIR = PROJECT_ROOT / "results" / "reproduced"


def load_config(dataset, treatment, method):
    path = PROJECT_ROOT / "experiments" / "config" / dataset / f"config_{method}.yaml"
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    config["treat"] = treatment
    return config


def load_hyperparameters(dataset, config):
    if not config["load_hyperparam"]:
        fixed = dict(hidden_size_lstm=10, hidden_size_lstm2=10,
                     hidden_size_body=10, hidden_size_head=10,
                     lr=5e-4, dropout=0, batch_size=100)
        return fixed, fixed.copy()

    path = PROJECT_ROOT / "configs" / "hyperparameters" / f"{dataset}.yaml"
    with path.open(encoding="utf-8") as stream:
        studies = yaml.safe_load(stream)
    prefix = f"deepace/study_deepace_tar_treat{config['treat']}_int"
    return studies[f"{prefix}1"], studies[f"{prefix}2"]
