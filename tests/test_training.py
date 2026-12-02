import math
import numpy as np
import torch

from sklearn.preprocessing import StandardScaler

from tests.test_forward_loss import (
    original,
    replica,
    parameter_pairs,
    data,
    author,
    check
)


# 1. Compare the epoch-dependent targeting weights.
for epoch in [0, 1, 9, 99]:

    expected = (
        2 / (1 + math.exp(-10 * (epoch + 1)))
    ) - 1

    actual = replica.targeting_weight(epoch)

    assert abs(actual - expected) < 1e-7

print("\nTargeting weight schedule: PASS")


# 2. Compare consecutive optimizer updates.
original.train()
replica.train()

original_optimizer = torch.optim.Adam(
    original.parameters(),
    lr=original.optimizer.param_groups[0]["lr"]
)

replica_optimizer = torch.optim.Adam(
    replica.parameters(),
    lr=original.optimizer.param_groups[0]["lr"]
)

for epoch in range(3):

    original_optimizer.zero_grad()
    replica_optimizer.zero_grad()

    torch.manual_seed(123 + epoch)

    inputs = original.format_input(data)

    q_f, q_eps, q_cf, g = original(inputs)

    lamb = torch.tensor(
        2 / (1 + math.exp(-10 * (epoch + 1))) - 1
    )

    loss_original = author.obj_deepace(
        g,
        inputs[2],
        q_f,
        q_eps,
        q_cf,
        inputs[1],
        original.alpha,
        original.beta * lamb
    )[0]

    torch.manual_seed(123 + epoch)

    loss_replica = replica.compute_loss(
        data, epoch
    )[0]

    check(
        f"Training loss, step {epoch + 1}",
        loss_replica,
        loss_original
    )

    loss_original.backward()
    loss_replica.backward()

    original_optimizer.step()
    replica_optimizer.step()

    for local, reference in parameter_pairs:

        for p_local, p_ref in zip(
            local.parameters(),
            reference.parameters()
        ):

            torch.testing.assert_close(
                p_local,
                p_ref,
                rtol=1e-4,
                atol=1e-6
            )

    print(
        f"Optimizer update {epoch + 1}: PASS"
    )


# 3. Compare mean potential outcome estimation.
data_np = data.detach().numpy()

scaler = StandardScaler()

scaler.fit(
    data_np[:, :, 0].reshape(-1, 1)
)

for dropout in [False, True]:

    for y_scaler in [None, scaler]:

        torch.manual_seed(456)

        expected = original.estimate_avg_outcome(
            data_np,
            y_scaler=y_scaler,
            dropout=dropout
        )

        torch.manual_seed(456)

        actual = replica.estimate_avg_outcome(
            data_np,
            y_scaler=y_scaler,
            dropout=dropout
        )

        np.testing.assert_allclose(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-6
        )

        print(
            "Average outcome estimation: PASS | "
            f"Dropout={dropout} | "
            f"Rescaling={y_scaler is not None}"
        )


print("\nALL TRAINING PARITY TESTS PASSED")
