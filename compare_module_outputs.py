"""Write numeric DeepACE comparisons using the project's existing test inputs."""

import argparse
from collections import defaultdict
import importlib
import inspect
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch


def compare(project_root, author_root):
    pairs = defaultdict(list)

    def record(group, name, local, reference):
        def flatten(values):
            if isinstance(values, torch.Tensor):
                values = values.detach().cpu().numpy()
            return np.asarray(values, dtype=np.float64).ravel().copy()

        pairs[group, name].append((flatten(local), flatten(reference)))

    original_torch_assert = torch.testing.assert_close
    original_numpy_assert = np.testing.assert_allclose

    def torch_check(actual, expected, *args, **kwargs):
        original_torch_assert(actual, expected, *args, **kwargs)
        caller = inspect.currentframe().f_back
        module = caller.f_globals.get("__name__")
        context = caller.f_locals
        if caller.f_code.co_name == "check":
            label = context["name"]
            if module == "tests.test_networks":
                record("Network", label, actual, expected)
            elif module == "tests.test_forward_loss":
                parent = caller.f_back
                if parent.f_globals.get("__name__") == "tests.test_training":
                    record("Training", label, actual, expected)
                else:
                    mode = parent.f_locals.get("mode", "input")
                    record(f"Forward ({mode})", label, actual, expected)
        elif module == "tests.test_forward_loss":
            local_parameter = context.get("p_local")
            if local_parameter is not None and actual is local_parameter.grad:
                record(f"Forward ({context['mode']})", "Gradients", actual, expected)
            else:
                record("Forward (input)", "Parameter initialization", actual, expected)
        elif module == "tests.test_training":
            record("Training", f"Adam update, step {context['epoch'] + 1}", actual, expected)

    def numpy_check(actual, expected, *args, **kwargs):
        original_numpy_assert(actual, expected, *args, **kwargs)
        caller = inspect.currentframe().f_back
        if caller.f_globals.get("__name__") == "tests.test_training":
            context = caller.f_locals
            dropout = "on" if context["dropout"] else "off"
            rescale = "on" if context["y_scaler"] is not None else "off"
            record("Training", f"Mean outcome (dropout {dropout}, rescale {rescale})",
                   actual, expected)

    with patch.object(sys, "path", [str(project_root), *sys.path]), \
         patch.object(sys, "argv", [__file__, str(author_root)]), \
         patch.object(torch.testing, "assert_close", torch_check), \
         patch.object(np.testing, "assert_allclose", numpy_check):
        importlib.import_module("tests.test_networks")
        importlib.import_module("tests.test_training")

    return pairs


def make_report(pairs):
    lines = [
        "# DeepACE Module Output Comparison",
        "",
        "The value columns show the exact scalar output or the mean of all tensor "
        "elements. Errors are computed element by element before aggregation.",
        "",
        "| Stage | Output | Values | Authors | Reimplementation | Max absolute error | Mean absolute error |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (group, name), observations in pairs.items():
        local = np.concatenate([sample[0] for sample in observations])
        reference = np.concatenate([sample[1] for sample in observations])
        error = np.abs(local - reference)
        lines.append(
            f"| {group} | {name} | {local.size} | {reference.mean():.12g} | "
            f"{local.mean():.12g} | {error.max():.9e} | {error.mean():.9e} |"
        )
    lines += [
        "",
        "Generated from the project's numerical comparison tests with generated test tensors. No MIMIC data was used.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("author_root", type=Path, help="Local checkout of the authors' implementation.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, default=Path("DeepACE_Module_Output_Comparison.md"))
    args = parser.parse_args()
    if not (args.project_root / "tests" / "test_training.py").is_file():
        parser.error("--project-root must point to the DeepACE project containing the tests.")
    if not (args.author_root / "models" / "deepace.py").is_file():
        parser.error("author_root must point to a local checkout of the authors' DeepACE project.")
    pairs = compare(args.project_root.resolve(), args.author_root.resolve())
    if not pairs:
        raise RuntimeError("No numerical comparisons were captured.")
    args.output.write_text(make_report(pairs), encoding="utf-8")
    print(f"Wrote {len(pairs)} comparison rows to {args.output.resolve()}")


if __name__ == "__main__":
    main()
