import distutils.version
import sys
import importlib
from pathlib import Path

import numpy as np
import torch

from models.encoder import VariationalLSTM
from models.heads import OutcomeHead, PropensityHead


# Locate the original DeepACE repository.
author_root = Path(sys.argv[1]).resolve()

assert (author_root / "models" / "deepace.py").exists()
assert (author_root / "models" / "general_models.py").exists()


# Import the original repository without mixing model packages.
local_modules = {
    name: module
    for name, module in sys.modules.items()
    if name == "models" or name.startswith("models.")
}

for name in local_modules:
    sys.modules.pop(name, None)

sys.path.insert(0, str(author_root))

try:
    author_general = importlib.import_module(
        "models.general_models"
    )
    author_deepace = importlib.import_module(
        "models.deepace"
    )
finally:
    sys.path.pop(0)

    for name in list(sys.modules):
        if name == "models" or name.startswith("models."):
            sys.modules.pop(name, None)

    sys.modules.update(local_modules)


# Test configuration: tensor sizes only, not an experiment.
torch.manual_seed(42)

config = {
    "hidden_size_lstm": 16,
    "hidden_size_body": 16,
    "hidden_size_head": 8,
    "dropout": 0.2,
    "lr": 0.001
}

T = 4
regime = np.ones(T, dtype=np.float32)

original = author_deepace.DeepACE(
    config=config,
    input_size=5,
    a_int=regime
)


def check(name, actual, expected):

    torch.testing.assert_close(
        actual,
        expected,
        rtol=1e-5,
        atol=1e-6
    )

    error = (
        actual - expected
    ).abs().max().item()

    print(
        f"{name}: PASS | "
        f"Max difference: {error:.8f}"
    )


# ==========================================
# 1. Variational LSTM
# ==========================================

encoder = VariationalLSTM(
    input_size=5,
    hidden_size=16,
    dropout_rate=0.2
)

encoder.load_state_dict(
    original.lstm.state_dict()
)

x = torch.randn(6, T, 5)

for training in [False, True]:

    original.lstm.train(training)
    encoder.train(training)

    torch.manual_seed(123)
    expected, expected_states = original.lstm(x)

    torch.manual_seed(123)
    actual, actual_states = encoder(x)

    mode = "train" if training else "eval"

    check(
        f"LSTM output ({mode})",
        actual,
        expected
    )

    check(
        f"LSTM hidden state ({mode})",
        actual_states[0],
        expected_states[0]
    )

    check(
        f"LSTM cell state ({mode})",
        actual_states[1],
        expected_states[1]
    )


# ==========================================
# 2. Outcome and propensity heads
# ==========================================

original.eval()

h = torch.randn(6, 16)
a = torch.randint(0, 2, (6,)).float()

with torch.no_grad():

    for t in range(T):

        q_head = OutcomeHead(16, 8)
        g_head = PropensityHead(16, 8)

        q_head.fc1.load_state_dict(
            original.Qhat_1[t].state_dict()
        )
        q_head.fc2.load_state_dict(
            original.Qhat_2[t].state_dict()
        )

        g_head.fc1.load_state_dict(
            original.propnets_1[t].state_dict()
        )
        g_head.fc2.load_state_dict(
            original.propnets_2[t].state_dict()
        )

        q_input = torch.cat(
            [h, a.unsqueeze(-1)],
            dim=-1
        )

        expected_q = original.Qhat_2[t](
            torch.nn.functional.elu(
                original.dropout(
                    original.Qhat_1[t](q_input)
                )
            )
        ).squeeze(-1)

        expected_g = torch.sigmoid(
            original.propnets_2[t](
                torch.nn.functional.elu(
                    original.dropout(
                        original.propnets_1[t](h)
                    )
                )
            )
        ).squeeze(-1)

        check(
            f"Outcome Head {t}",
            q_head(h, a),
            expected_q
        )

        check(
            f"Propensity Head {t}",
            g_head(h),
            expected_g
        )


print("\nALL NETWORK PARITY TESTS PASSED")
