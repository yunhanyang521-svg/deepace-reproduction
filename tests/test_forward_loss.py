import distutils.version
import sys
import importlib
from pathlib import Path

import numpy as np
import torch

from models.deepace import DeepACE, obj_deepace


author_root = Path(sys.argv[1]).resolve()

local_modules = {
    name: module
    for name, module in sys.modules.items()
    if name == "models" or name.startswith("models.")
}

for name in local_modules:
    sys.modules.pop(name, None)

sys.path.insert(0, str(author_root))

try:
    author = importlib.import_module("models.deepace")
finally:
    sys.path.pop(0)

    for name in list(sys.modules):
        if name == "models" or name.startswith("models."):
            sys.modules.pop(name, None)

    sys.modules.update(local_modules)


def check(name, actual, expected):

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6
    )

    error = (actual - expected).abs().max().item()

    print(f"{name}: PASS | Max difference: {error:.8f}")


config = {
    "hidden_size_lstm": 16,
    "hidden_size_body": 16,
    "hidden_size_head": 8,
    "dropout": 0.2,
    "lr": 0.001
}

T = 4

regime = np.array(
    [0, 1, 1, 0],
    dtype=np.float32
)

torch.manual_seed(42)

original = author.DeepACE(
    config=config,
    input_size=5,
    a_int=regime
)

torch.manual_seed(42)

replica = DeepACE(
    config=config,
    input_size=5,
    a_int=regime
)


# Map corresponding parameters between implementations.
parameter_pairs = [
    (replica.lstm, original.lstm),
    (replica.body1, original.body1),
    (replica.propnet_1, original.propnet_1),
    (replica.propnet_2, original.propnet_2),
    (replica.target, original.target)
]

for t in range(T):

    parameter_pairs.extend([
        (replica.q_heads[t].fc1, original.Qhat_1[t]),
        (replica.q_heads[t].fc2, original.Qhat_2[t]),
        (replica.g_heads[t].fc1, original.propnets_1[t]),
        (replica.g_heads[t].fc2, original.propnets_2[t])
    ])

# Verify initialization and transfer reference parameters.
for local, reference in parameter_pairs:

    for key, value in local.state_dict().items():
        torch.testing.assert_close(
            value,
            reference.state_dict()[key]
        )

    local.load_state_dict(reference.state_dict())

print("Parameter initialization: PASS")


# Nonzero epsilon ensures the targeting operation is tested.
with torch.no_grad():

    original.target.epsilon.fill_(0.025)
    replica.target.epsilon.fill_(0.025)


# Numerical test tensors, not experimental data.
data = torch.randn(8, T, 6)

data[:, :, 1] = torch.randint(
    0, 2, (8, T)
).float()

# Ensure that the batch contains intervention-adherent subjects.
data[0:2, :, 1] = torch.from_numpy(regime)


# 1. Input formatting parity.
input_original = original.format_input(data)
input_replica = replica.format_input(data)

for name, actual, expected in zip(
    ["Encoder input", "Final outcome", "Treatments"],
    input_replica,
    input_original
):
    check(name, actual, expected)


# 2. Forward and loss parity in evaluation and training modes.
names = [
    "Factual Q",
    "Targeted Q",
    "Intervention Q",
    "Propensity"
]

for training in [False, True]:

    original.train(training)
    replica.train(training)

    original.zero_grad()
    replica.zero_grad()

    mode = "train" if training else "eval"

    print(f"\n--- {mode.upper()} MODE ---")

    torch.manual_seed(123)
    output_original = original(input_original)

    torch.manual_seed(123)
    output_replica = replica(input_replica)

    for name, actual, expected in zip(
        names,
        output_replica,
        output_original
    ):
        check(name, actual, expected)

    assert not output_replica[2].requires_grad

    print("Counterfactual stop-gradient: PASS")

    qf_o, qe_o, qc_o, g_o = output_original
    qf_r, qe_r, qc_r, g_r = output_replica

    loss_original = author.obj_deepace(
        g_o, input_original[2],
        qf_o, qe_o, qc_o,
        input_original[1],
        1.0, 1.0
    )

    loss_replica = obj_deepace(
        g_r, input_replica[2],
        qf_r, qe_r, qc_r,
        input_replica[1],
        1.0, 1.0
    )

    for name, actual, expected in zip(
        [
            "Total loss",
            "Outcome loss",
            "Treatment loss",
            "Targeting loss"
        ],
        loss_replica,
        loss_original
    ):
        check(name, actual, expected)

    # 3. Gradient parity.
    loss_original[0].backward()
    loss_replica[0].backward()

    gradient_count = 0

    for local, reference in parameter_pairs:

        for p_local, p_ref in zip(
            local.parameters(),
            reference.parameters()
        ):

            if p_ref.grad is None:
                assert p_local.grad is None
                continue

            torch.testing.assert_close(
                p_local.grad,
                p_ref.grad,
                rtol=1e-4,
                atol=1e-6
            )

            gradient_count += 1

    print(
        f"Gradient parity: PASS "
        f"({gradient_count} parameter tensors)"
    )


print("\nALL FORWARD AND LOSS PARITY TESTS PASSED")
