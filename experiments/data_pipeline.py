"""Data and intervention protocols for the DeepACE reproduction."""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler


def interventions(steps, treatment, dataset):
    schedules = {
        "sim": {1: [(5, 10)], 2: [(3, 13)], 3: [(0, None)]},
        "mimic": {1: [(3, 7), (12, 15)], 2: [(3, 7), (10, 15)],
                  3: [(1, 5), (12, 15)]},
    }
    active = np.zeros(steps)
    for start, end in schedules[dataset][treatment]:
        active[start:end] = 1
    return active, np.zeros(steps)


def _lagged(outcomes):
    return np.pad(outcomes[:, :-1], ((0, 0), (1, 0)))


def _trajectory(outcomes, treatment, covariates):
    return np.concatenate(
        (outcomes[..., None], treatment[..., None], covariates,
         _lagged(outcomes)[..., None]),
        axis=-1,
    )


def standardize_data(trajectory):
    scaled = trajectory.copy()
    outcomes = trajectory[..., 0]
    outcome_scaler = StandardScaler().fit(outcomes.reshape(-1, 1))
    scaled[..., 0] = outcome_scaler.transform(
        outcomes.reshape(-1, 1)
    ).reshape(outcomes.shape)
    scaled[..., 2:-1] = _standardize_features(trajectory[..., 2:-1])
    scaled[..., -1] = _lagged(scaled[..., 0])
    return scaled, outcome_scaler


def _standardize_features(features):
    # Fit each feature over all subjects and time points.
    standardized = np.empty_like(features)
    for column in range(features.shape[-1]):
        values = features[..., column]
        standardized[..., column] = StandardScaler().fit_transform(
            values.reshape(-1, 1)
        ).reshape(values.shape)
    return standardized


def simulate_synthetic(config, active, control):
    n, steps, order, p = (config[key] for key in ("n", "T", "lag", "p"))
    start = order + config["burn"]
    length = start + steps
    signs = 2 * np.random.binomial(1, 0.5, order) - 1
    autoregressive, exposure_effect = [], []
    for k in range(order - 1):
        center = 1 / (k + 2)
        autoregressive.append(np.random.normal(center, 0.02, p))
        exposure_effect.append(np.random.normal(center, 0.02, p) * signs[k])
    x_weights = np.asarray(autoregressive).flatten()[::-1].reshape(-1, p)
    a_weights = np.asarray(exposure_effect).flatten()[::-1].reshape(-1, p)
    y_weights = ((-1.0) ** np.arange(order) / np.arange(1, order + 1))[::-1]

    x_noise = np.random.normal(0, config["noise_X"], (n, length, p))
    a_noise = np.random.normal(0, config["noise_A"], (n, length))
    y_noise = np.random.normal(0, config["noise_Y"], (n, length))
    initial_x = np.random.normal(0, config["noise_X"], x_noise.shape)
    initial_y = np.random.normal(0, config["noise_Y"], y_noise.shape)

    def evolve(covariates, treatment, outcomes, first, assign):
        for t in range(first, length):
            values = x_noise[:, t].copy()
            for lag, (wx, wa) in enumerate(zip(x_weights, a_weights), 1):
                past = t - lag
                values += wx * covariates[:, past] + (
                    0.25 * wa * (2 * treatment[:, past, None] - 1)
                )
            covariates[:, t] = np.tanh(values)
            if assign:
                interaction = covariates[:, t].mean(axis=1)
                for lag in range(1, order):
                    interaction *= covariates[:, t - lag].mean(axis=1)
                score = np.tan(interaction) + a_noise[:, t] + outcomes[:, t - 1] / p
                treatment[:, t] = expit(score) > 0.5
            history = treatment[:, t - order + 1:t + 1]
            effects = np.array([np.dot(y_weights, 2 * row - 1) for row in history])
            outcomes[:, t] = covariates[:, t].mean(axis=1) + y_noise[:, t] + 0.5 * effects
        return covariates, treatment, outcomes

    factual = evolve(initial_x, np.zeros((n, length)), initial_y, order, True)

    def under(schedule):
        x, a, y = (array.copy() for array in factual)
        a[:, start:] = schedule
        return evolve(x, a, y, start, False)

    return tuple(
        _trajectory(y[:, start:], a[:, start:], x[:, start:])
        for x, a, y in (factual, under(active), under(control))
    )


def load_mimic_covariates(data_path, config):
    columns = config["vitals"]
    static = config["static_features"]
    steps = config["T"]
    with pd.HDFStore(data_path, mode="r") as store:
        vitals = store["/vitals_labs_mean"][columns].droplevel(["hadm_id", "icustay_id"])
        if static is not None and "age" in static:
            ages = store["/patients"]["age"].droplevel(["hadm_id", "icustay_id"])
        else:
            ages = None

    vitals = vitals.ffill().bfill()
    counts = vitals.groupby(level="subject_id").size()
    eligible = counts.index[counts >= 2 * steps]
    if ages is not None:
        eligible = eligible.intersection(ages.index[ages < 100])
    selected = np.random.choice(eligible, size=config["n"], replace=False)
    sampled = vitals.loc[selected].groupby(level="subject_id", sort=True)
    trajectories = np.stack([rows.iloc[:steps].to_numpy() for _, rows in sampled])
    return _standardize_features(trajectories)


def simulate_mimic(config, active, control, covariates):
    n, steps, _ = covariates.shape
    order = config["lag"]
    weights = (-1.0) ** np.arange(order) / np.arange(1, order + 1)
    a_noise = np.random.normal(0, config["noise_A"], (n, steps))
    y_noise = np.random.normal(0, config["noise_Y"], (n, steps))
    mean_vitals = covariates.mean(axis=2)
    early_vitals = covariates[..., :5].mean(axis=2)
    late_vitals = covariates[..., 5:].mean(axis=2)
    midpoint = steps / 2

    def outcomes_under(schedule):
        treatment = (np.zeros((n, steps)) if schedule is None
                     else np.broadcast_to(schedule, (n, steps)).copy())
        outcomes = np.zeros_like(treatment)
        medication = np.full(n, midpoint - 3)
        for t in range(steps):
            if schedule is None:
                score = a_noise[:, t] - np.tanh(medication - midpoint)
                for lag in range(min(order, t + 1)):
                    score += weights[lag] * mean_vitals[:, t - lag]
                for lag in range(min(order - 1, t)):
                    score += weights[lag] * np.tanh(outcomes[:, t - 1 - lag] / 2)
                treatment[:, t] = expit(score) > 0.5
            magnitude = mean_vitals[:, t]
            if t > 1:
                magnitude = magnitude * np.tanh(outcomes[:, t - 1])
            medication += (2 * treatment[:, t] - 1) * np.abs(magnitude)
            if t:
                medication += 2 * treatment[:, t - 1] - 1
            np.clip(medication, 0, steps, out=medication)

            signal = 0
            for lag in range(min(order, t + 1)):
                prev = t - lag
                exposure = treatment[:, prev]
                signal += weights[lag] * np.tanh(
                    np.sin(early_vitals[:, prev] * t) * exposure
                    + np.cos(late_vitals[:, prev] * t) * exposure
                )
            outcomes[:, t] = 5 * signal + y_noise[:, t]
        return _trajectory(outcomes, treatment, covariates)

    return tuple(outcomes_under(schedule) for schedule in (None, active, control))
