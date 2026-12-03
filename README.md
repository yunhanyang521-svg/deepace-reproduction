# DeepACE Reproduction

This project reproduces the DeepACE model experiments for *Estimating average causal effects from patient trajectories*. It includes the project's PyTorch model and training loop, a local implementation of the synthetic and semi-synthetic data protocols, and the previously completed results. The two main experiments run with the files in this project and require no path to the original author's repository.

See the [reproduction report](DeepACE_Module_Output_Comparison.md) for the implementation details, module checks, and comparisons with Tables 2 and 3 of the paper.

## Setup

Use Python 3.9. From the project root, create an environment and install the pinned packages:

```sh
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Apple Silicon, use a Conda environment with the HDF5 reader for MIMIC:

```sh
conda create -n deepace-review python=3.9 numpy=1.21.5 pytables=3.7.0
conda activate deepace-review
python -m pip install -r requirements.txt
```

The MIMIC experiment reads a preprocessed MIMIC-III dataset from `datasets/mimic/all_hourly_data.h5`. Obtain access and prepare the file according to [PhysioNet's MIMIC-III instructions](https://physionet.org/content/mimiciii/1.4/) and the [original experiment's data instructions](https://github.com/DennisFrauen/DeepACE#semi-synthetic-data). The shareable code archive omits the HDF5 file. The synthetic experiment needs no external dataset.

## Run the main experiments

```sh
python -m experiments.run_synthetic --treat 1 --method deepace_tar --repetitions 1
python -m experiments.run_mimic --treat 1 --method deepace_tar --repetitions 1
```

Use `--treat 2` or `--treat 3` to select other intervention schedules. Use `--method deepace` for the run without targeting. Omit `--repetitions` to use the count in the experiment YAML. Both variants use the same tuned hyperparameters as the previous experiments.

- `models/` contains the model and the training loop in `models/train_deepace.py`.
- `experiments/data_pipeline.py` implements the data and intervention protocols and standardizes the input.
- `experiments/config/{sim,mimic}/` contains the experiment settings. `configs/hyperparameters/` contains the tuned settings exported from the original Optuna studies. The runners load these YAML files directly.
- `results/` contains all 18 completed CSVs. New main-experiment runs write to `results/reproduced/`.

## Original local baseline and comparison scripts

The original baseline runner and model comparison scripts accept the path to an existing local copy of the author repository. Use the same prepared checkout and Python/R environment as in the historical baseline runs. The upstream checkout needs its original configuration, Optuna study files and any local compatibility changes used for those runs. For a baseline MIMIC run, that checkout also needs the H5 at its original dataset path.

```sh
export AUTHOR_ROOT='/path/to/local/original/DeepACE'
python -m experiments.run_baselines "$AUTHOR_ROOT" --dataset sim --treat 1
python -m tests.test_networks "$AUTHOR_ROOT"
python -m tests.test_forward_loss "$AUTHOR_ROOT"
python -m tests.test_training "$AUTHOR_ROOT"
```

Use `--dataset mimic` for the MIMIC baseline. The original baseline runner writes directly to `results/baseline_<dataset>_treat<setting>_rep5.csv`, replacing the archived CSV for that combination if it exists. SNM can return missing estimates when its solver encounters a singular matrix.

## Sources

The model and experiment code was developed consulting [Dennis Frauen's DeepACE implementation](https://github.com/DennisFrauen/DeepACE). The project's data protocols, configuration and tuned values follow the original experiments. The archived baseline CSVs were generated with the original baseline implementation.
