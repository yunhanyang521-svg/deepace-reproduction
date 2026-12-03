# DeepACE Reproduction Report

This reproduction covers the synthetic experiment in Table 2 and the MIMIC-III semi-synthetic experiment in Table 3. Both include three treatment setups, the targeted DeepACE model, its ablation, and the nine published baselines. The real-world low-back-pain case study is outside the scope of this reproduction.

## Implementation and Code Structure

- [`models/encoder.py`](models/encoder.py) and [`models/heads.py`](models/heads.py) separate the variational LSTM, outcome heads, and propensity heads into PyTorch modules. The authors' model keeps the layers for the time-specific heads in parallel lists.
- [`models/deepace.py`](models/deepace.py) implements the counterfactual forward pass, targeting update, and recursive loss. [`models/train_deepace.py`](models/train_deepace.py) uses explicit PyTorch minibatch, Adam, and validation steps in place of the authors' Lightning trainer.
- [`experiments/data_pipeline.py`](experiments/data_pipeline.py) implements the synthetic trajectories, MIMIC covariate loading and semi-synthetic outcomes, and standardization. Both main runners read local YAML configurations and exported tuned parameters. The [baseline runner](experiments/run_baselines.py) invokes the authors' baseline implementations in a local checkout.

On matched test inputs, the network, forward/loss, and training-update scripts all passed against the authors' implementation. The largest absolute forward-output or loss difference was approximately `1.19e-7`. These checks used generated test tensors.

## Experimental Results Comparison

The metric is absolute ACE estimation error, `|estimated ACE − true ACE|`, so lower values are better. Each cell shows **published mean ± SD → local mean ± SD**. Published values retain the paper’s two-decimal precision. The local DeepACE and ablation results use the sample standard deviation across five recorded repetitions. Baseline mean and SD come from the saved baseline summaries. The six local SNMM summaries each have a mean but no SD, consistent with one valid estimate per five scheduled runs. An unavailable SD is shown as `NA`.

### Synthetic data · Table 2

| Method | Setup 1 | Setup 2 | Setup 3 |
| --- | ---: | ---: | ---: |
| DeepACE | 0.04 ± 0.02 → 0.085 ± 0.121 | 0.09 ± 0.07 → 0.098 ± 0.065 | 0.18 ± 0.08 → 0.164 ± 0.107 |
| DeepACE without targeting | 0.04 ± 0.03 → 0.038 ± 0.030 | 0.10 ± 0.09 → 0.100 ± 0.085 | 0.15 ± 0.11 → 0.146 ± 0.107 |
| MSM | 0.24 ± 0.18 → 0.237 ± 0.177 | 0.27 ± 0.19 → 0.270 ± 0.186 | 0.21 ± 0.10 → 0.211 ± 0.096 |
| Iterative G-computation | 0.26 ± 0.23 → 0.261 ± 0.225 | 0.34 ± 0.26 → 0.345 ± 0.263 | 0.32 ± 0.27 → 0.323 ± 0.266 |
| G-formula | 0.14 ± 0.10 → 0.136 ± 0.104 | 0.44 ± 0.25 → 0.435 ± 0.245 | 0.86 ± 0.45 → 0.861 ± 0.447 |
| SNMM | 0.39 ± 0.04 → 0.372 ± NA | 0.47 ± 0.02 → 0.402 ± NA | 0.35 ± 0.02 → 0.337 ± NA |
| LTMLE (GLM) | 0.20 ± 0.19 → 0.196 ± 0.193 | 0.25 ± 0.19 → 0.254 ± 0.200 | 0.33 ± 0.24 → 0.300 ± 0.219 |
| LTMLE (Super Learner) | 0.13 ± 0.08 → 0.152 ± 0.161 | 0.14 ± 0.12 → 0.092 ± 0.076 | 0.19 ± 0.13 → 0.193 ± 0.074 |
| R-MSN | 0.20 ± 0.10 → 0.196 ± 0.100 | 0.52 ± 0.32 → 0.517 ± 0.321 | 0.95 ± 0.52 → 0.946 ± 0.518 |
| CRN | 0.20 ± 0.10 → 0.198 ± 0.098 | 0.52 ± 0.32 → 0.520 ± 0.318 | 0.95 ± 0.52 → 0.947 ± 0.518 |
| G-Net | 0.18 ± 0.08 → 0.181 ± 0.059 | 0.46 ± 0.26 → 0.426 ± 0.300 | 0.97 ± 0.38 → 1.000 ± 0.410 |

The ablation reproduces the published means to two decimals across all setups, and several baselines are close to the paper. Targeted DeepACE differs most in Setup 1, where one of five repetitions had an error of 0.298 and the other four ranged from 0.005 to 0.062. This explains the higher local mean and SD for that cell. In Setup 2, LTMLE with Super Learner has a slightly lower local error than targeted DeepACE (0.092 versus 0.098), reversing their published order. In Setup 3, the ablation has a lower mean than the targeted variant in both sets of results.

### MIMIC-III semi-synthetic data · Table 3

| Method | Setup 1 | Setup 2 | Setup 3 |
| --- | ---: | ---: | ---: |
| DeepACE | 0.18 ± 0.14 → 0.151 ± 0.191 | 0.12 ± 0.14 → 0.192 ± 0.120 | 0.16 ± 0.10 → 0.153 ± 0.101 |
| DeepACE without targeting | 0.18 ± 0.17 → 0.235 ± 0.156 | 0.25 ± 0.11 → 0.298 ± 0.100 | 0.21 ± 0.07 → 0.228 ± 0.085 |
| MSM | 2.35 ± 0.64 → 2.396 ± 0.641 | 3.06 ± 0.67 → 3.137 ± 0.949 | 2.47 ± 0.95 → 2.210 ± 1.684 |
| Iterative G-computation | 0.81 ± 0.35 → 0.441 ± 0.218 | 0.72 ± 0.72 → 0.634 ± 0.322 | 1.90 ± 1.06 → 1.119 ± 0.900 |
| G-formula | 0.32 ± 0.27 → 0.285 ± 0.246 | 0.31 ± 0.20 → 0.248 ± 0.222 | 0.32 ± 0.27 → 0.285 ± 0.247 |
| SNMM | 0.28 ± 0.33 → 0.506 ± NA | 0.52 ± 0.26 → 0.393 ± NA | 1.96 ± 2.36 → 3.064 ± NA |
| LTMLE (GLM) | 0.82 ± 0.35 → 0.439 ± 0.216 | 0.72 ± 0.72 → 0.634 ± 0.325 | 1.84 ± 1.13 → 1.288 ± 1.230 |
| LTMLE (Super Learner) | 0.96 ± 1.01 → 1.627 ± 1.158 | 0.92 ± 1.17 → 0.958 ± 1.114 | 0.76 ± 0.47 → 0.770 ± 0.416 |
| R-MSN | 2.35 ± 0.14 → 2.133 ± 0.210 | 2.32 ± 0.18 → 2.116 ± 0.191 | 2.36 ± 0.14 → 2.135 ± 0.210 |
| CRN | 2.53 ± 0.03 → 2.567 ± 0.054 | 2.53 ± 0.04 → 2.576 ± 0.055 | 2.52 ± 0.04 → 2.567 ± 0.053 |
| G-Net | 0.67 ± 0.15 → 0.569 ± 0.112 | 0.65 ± 0.17 → 0.576 ± 0.132 | 0.67 ± 0.15 → 0.564 ± 0.114 |

Targeted DeepACE has the lowest local mean error in all three setups and improves on the local ablation in each one. The overall pattern supports the paper’s targeting result, though the individual estimates differ. The largest targeted-model gap is in Setup 2 (0.192 locally versus 0.12 in the paper). Several baselines also differ materially, including iterative G-computation in Setup 3 (1.119 versus 1.90) and LTMLE with Super Learner in Setup 1 (1.627 versus 0.96).

### Interpreting differences

A singular-matrix error was observed in the local SNMM solver. Its means are based on fewer estimates than the other methods, so they should be interpreted separately. The local LTMLE Super Learner run also used a compatibility fallback for failed or non-finite learner fits. Its effect on the reported differences was not isolated. The explicit PyTorch loop and the authors’ Lightning runner differ in orchestration, and the MIMIC comparison relies on the locally prepared covariates and the installed R packages. The available results do not isolate the effects of those conditions. The two tables compare the observed five-run summaries with the published figures.

