import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_baselines(author_root, dataset, treat):

    result_dir = PROJECT_ROOT / "results"
    result_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        result_dir
        / f"baseline_{dataset}_treat{treat}_rep5.csv"
    )

    # Execute the original experiments in an isolated process.
    # This prevents conflicts between the two models packages.
    script = """
import sys
import yaml
import distutils.version

dataset = sys.argv[1]
treat = int(sys.argv[2])
output_path = sys.argv[3]

if dataset == "sim":
    from experiments.run_experiments_sim import perform_experiments
else:
    from experiments.run_experiments_mimic import perform_experiments

# Use the original experimental settings.
with open(
    f"experiments/config/{dataset}/config_deepace_tar.yaml",
    "r"
) as file:
    config = yaml.safe_load(file)

# Select the baselines reported in the paper.
config["methods"] = [
    "msm",
    "gcomp",
    "gcomp_par",
    "snm",
    "ltmle",
    "ltmle_super",
    "rmsn",
    "crn",
    "gnet"
]

config["treat"] = treat
config["number_exp"] = 5

print("Dataset:", dataset)
print("Treatment setup:", treat)
print("Methods:", config["methods"])

# Run the original author's experimental pipeline.
results = perform_experiments(
    config,
    return_results=True
)

# Save the original baseline results.
results.to_csv(output_path, index=False)

print("Results saved to:", output_path)
"""

    subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            dataset,
            str(treat),
            str(output_path)
        ],
        cwd=str(author_root),
        check=True
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "author_root",
        type=Path
    )

    parser.add_argument(
        "--dataset",
        choices=["sim", "mimic"],
        required=True
    )

    parser.add_argument(
        "--treat",
        type=int,
        choices=[1, 2, 3],
        required=True
    )

    args = parser.parse_args()

    run_baselines(
        author_root=args.author_root.resolve(),
        dataset=args.dataset,
        treat=args.treat
    )
