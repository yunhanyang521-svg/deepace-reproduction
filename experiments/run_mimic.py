import argparse

import numpy as np
import pandas as pd

from experiments.data_pipeline import (
    interventions, load_mimic_covariates, simulate_mimic, standardize_data,
)
from experiments.run_synthetic import set_seeds
from experiments.settings import MIMIC_DATA, RESULT_DIR, load_config, load_hyperparameters
from experiments.train_deepace import train_deepace


def generate_data(config, covariates):
    active, control = interventions(config["T"], config["treat"], "mimic")
    factual, treated, untreated = simulate_mimic(config, active, control, covariates)
    true_ace = float(np.mean(treated[:, -1, 0] - untreated[:, -1, 0]))
    scaled, scaler = standardize_data(factual)
    return scaled, true_ace, active, control, scaler


def run_experiments(
    treat,
    method,
    repetitions=None
):

    config = load_config("mimic", treat, method)

    # Preserve the original experiment seed.
    set_seeds(config["seed"])

    if repetitions is None:
        repetitions = config["number_exp"]

    # Check the required MIMIC data file.
    data_path = MIMIC_DATA

    if not data_path.is_file():
        raise FileNotFoundError(
            f"MIMIC data file not found: {data_path}"
        )

    # Load clinical covariates once before the
    # repeated semi-synthetic experiments.
    print("\nLoading original MIMIC-III covariates...")
    #加载真实协变量
    data_vitals = load_mimic_covariates(data_path, config)

    print("Covariate shape:", data_vitals.shape)

    params_1, params_2 = load_hyperparameters("mimic", config)

    # Preserve the MIMIC-specific loss weights.
    if method == "deepace_tar":
        alpha = 0.1
        beta = 0.05
    else:
        alpha = 0.0
        beta = 0.0

    print("\n--- MIMIC Experiment Configuration ---")
    print("Method:", method)
    print("Treatment setup:", treat)
    print("Sample size:", config["n"])
    print("Time steps:", config["T"])
    print("Covariates:", config["vitals"])
    print("Seed:", config["seed"])
    print("Repetitions:", repetitions)
    print("Alpha:", alpha)
    print("Beta:", beta)
    print("Intervention 1 parameters:", params_1)
    print("Intervention 2 parameters:", params_2)

    results = []

    result_dir = RESULT_DIR
    result_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        result_dir
        / f"mimic_{method}_treat{treat}_rep{repetitions}.csv"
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
        ) = generate_data(config, data_vitals)

        print("Data shape:", data.shape)
        print(f"True ACE: {true_ace:.6f}")

        # Train the independent DeepACE model
        # under intervention 1.
        print("\n--- Intervention 1 ---")
        #调用deepace
        model_1, val_loss_1 = train_deepace(
            config=params_1,
            data=data,
            a_int=a_int_1,
            epochs=100,
            alpha=alpha,
            beta=beta,
            tune_mode=False
        )

        # Train the independent DeepACE model
        # under intervention 2.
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

        # Estimate the mean potential outcomes.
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
            "dataset": "mimic",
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

        # Save results after each repetition.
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
        description=(
            "Independent DeepACE "
            "MIMIC semi-synthetic experiments."
        )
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
