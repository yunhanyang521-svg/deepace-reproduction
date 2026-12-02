import argparse
import random

import numpy as np
import pandas as pd
import torch

from experiments.data_pipeline import interventions, simulate_synthetic, standardize_data
from experiments.settings import RESULT_DIR, load_config, load_hyperparameters
from experiments.train_deepace import train_deepace


def set_seeds(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_data(config):
    active, control = interventions(config["T"], config["treat"], "sim")
    factual, treated, untreated = simulate_synthetic(config, active, control)
    true_ace = float(np.mean(treated[:, -1, 0] - untreated[:, -1, 0]))
    scaled, scaler = standardize_data(factual)
    return scaled, true_ace, active, control, scaler


def run_experiments(
    treat,
    method,
    repetitions=None
):

    config = load_config("sim", treat, method)
    set_seeds(config["seed"])

    params_1, params_2 = load_hyperparameters("sim", config)

    if repetitions is None:
        repetitions = config["number_exp"]

    # Preserve the authors' regularization settings.
    if method == "deepace_tar":
        alpha = 0.1
        beta = 0.01
    else:
        alpha = 0.0
        beta = 0.0

    print("\n--- Synthetic Experiment Configuration ---")
    print("Method:", method)
    print("Treatment setup:", treat)
    print("Sample size:", config["n"])
    print("Time steps:", config["T"])
    print("Seed:", config["seed"])
    print("Repetitions:", repetitions)
    print("Intervention 1 parameters:", params_1)
    print("Intervention 2 parameters:", params_2)

    results = []

    result_dir = RESULT_DIR
    result_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        result_dir
        / f"synthetic_{method}_treat{treat}_rep{repetitions}.csv"
    )

    for i in range(repetitions):

        print(f"\n{'=' * 50}")
        print(f"Experiment {i + 1}/{repetitions}")
        print(f"{'=' * 50}")

        (
            data,
            true_ace,
            a_int_1,
            a_int_2,
            y_scaler
        ) = generate_data(config)

        print("Data shape:", data.shape)
        print(f"True ACE: {true_ace:.6f}")

        # Train one independent model per intervention.
        print("\n--- Intervention 1 ---")

        model_1, val_loss_1 = train_deepace(
            config=params_1,
            data=data,
            a_int=a_int_1,
            epochs=100,
            alpha=alpha,
            beta=beta,
            tune_mode=False
        )

        print("\n--- Intervention 2 ---")

        model_2, val_loss_2 = train_deepace(
            config=params_2,
            data=data,
            a_int=a_int_2,
            epochs=100,
            alpha=alpha,
            beta=beta,
            tune_mode=False
        )

        # Estimate mean potential outcomes.
        mu_1 = float(
            model_1.estimate_avg_outcome(
                data, y_scaler
            )
        )

        mu_2 = float(
            model_2.estimate_avg_outcome(
                data, y_scaler
            )
        )

        estimated_ace = mu_1 - mu_2

        ace_error = abs(
            estimated_ace - true_ace
        )

        result = {
            "dataset": "synthetic",
            "method": method,
            "implementation": "independent",
            "treatment_setup": treat,
            "experiment": i,
            "seed": config["seed"],
            "mean_outcome_1": mu_1,
            "mean_outcome_2": mu_2,
            "true_ace": true_ace,
            "estimated_ace": estimated_ace,
            "ace_error": ace_error,
            "validation_loss_1": float(val_loss_1),
            "validation_loss_2": float(val_loss_2)
        }

        results.append(result)

        print("\n--- Experiment Results ---")
        print(f"E[Y^a1]:       {mu_1:.6f}")
        print(f"E[Y^a2]:       {mu_2:.6f}")
        print(f"True ACE:      {true_ace:.6f}")
        print(f"Estimated ACE: {estimated_ace:.6f}")
        print(f"ACE Error:     {ace_error:.6f}")

        # Save results after each completed experiment.
        pd.DataFrame(results).to_csv(
            output_path,
            index=False
        )

    df = pd.DataFrame(results)

    print("\n--- Final Results ---")
    print(df[[
        "experiment",
        "true_ace",
        "estimated_ace",
        "ace_error"
    ]])

    print(
        f"\nMean ACE Error: "
        f"{df['ace_error'].mean():.6f}"
    )

    if repetitions > 1:
        print(
            f"SD of ACE Error: "
            f"{df['ace_error'].std():.6f}"
        )

    print(f"\nResults saved to: {output_path}")

    return df


# ==================================================
# 6. Command-line interface
# ==================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Independent DeepACE synthetic experiments."
    )

    parser.add_argument(
        "--treat",
        type=int,
        choices=[1, 2, 3],
        default=1
    )

    parser.add_argument(
        "--method",
        choices=["deepace", "deepace_tar"],
        default="deepace_tar"
    )

    parser.add_argument(
        "--repetitions",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if (
        args.repetitions is not None
        and args.repetitions < 1
    ):
        parser.error("Repetitions must be positive.")

    run_experiments(
        treat=args.treat,
        method=args.method,
        repetitions=args.repetitions
    )
