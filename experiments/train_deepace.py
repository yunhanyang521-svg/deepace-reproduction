import numpy as np
import torch

from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from models.deepace import DeepACE


def train_deepace(
    config,
    data,
    a_int,
    epochs=100,
    alpha=1,
    beta=1,
    tune_mode=False
):
    """Train DeepACE using the original experimental settings."""

    # 1. Patient-level training and validation split.
    d_train, d_val = train_test_split(
        data,
        test_size=0.2,
        shuffle=False
    )

    d_train = torch.from_numpy(
        d_train.astype(np.float32)
    )

    d_val = torch.from_numpy(
        d_val.astype(np.float32)
    )

    train_loader = DataLoader(
        dataset=d_train,
        batch_size=config["batch_size"],
        shuffle=False
    )

    val_loader = DataLoader(
        dataset=d_val,
        batch_size=config["batch_size"],
        shuffle=False
    )

    # 2. Initialize an intervention-specific model.
    model = DeepACE(
        config=config,
        input_size=d_train.size(2) - 1,
        a_int=a_int,
        alpha=alpha,
        beta=beta
    )

    model.set_tune_mode(tune_mode)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"]
    )

    # 3. Validation routine.
    def validate(epoch):

        model.eval()

        total_loss = 0.0
        total_samples = 0

        with torch.no_grad():

            for batch in val_loader:

                loss, _, _, _ = model.compute_loss(
                    batch,
                    epoch,
                    validation=True
                )

                n_batch = batch.size(0)

                total_loss += loss.item() * n_batch
                total_samples += n_batch

        return total_loss / total_samples

    # Preserve the original Lightning sanity validation.
    model.eval()

    with torch.no_grad():

        for batch_idx, batch in enumerate(val_loader):

            if batch_idx >= 2:
                break

            model.compute_loss(
                batch,
                epoch=0,
                validation=True
            )

    # 4. Training loop.
    for epoch in range(epochs):

        model.train()

        total_loss = 0.0
        total_samples = 0

        for batch in train_loader:

            optimizer.zero_grad()

            loss, loss_y, loss_a, loss_target = (
                model.compute_loss(batch, epoch)
            )

            loss.backward()

            optimizer.step()

            n_batch = batch.size(0)

            total_loss += loss.item() * n_batch
            total_samples += n_batch

        train_loss = total_loss / total_samples

        val_loss = validate(epoch)

        if (
            epoch == 0
            or (epoch + 1) % 10 == 0
            or epoch == epochs - 1
        ):

            print(
                f"Epoch {epoch + 1:03d}/{epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f}"
            )

    # 5. Final validation.
    val_err = validate(epochs)

    return model, val_err


def estimate_ace(
    config_1,
    config_2,
    data,
    a_int_1,
    a_int_2,
    y_scaler=None,
    epochs=100,
    alpha=0.1,
    beta=0.01
):
    """Estimate ACE by training two intervention-specific models."""

    model_1, val_loss_1 = train_deepace(
        config=config_1,
        data=data,
        a_int=a_int_1,
        epochs=epochs,
        alpha=alpha,
        beta=beta
    )

    model_2, val_loss_2 = train_deepace(
        config=config_2,
        data=data,
        a_int=a_int_2,
        epochs=epochs,
        alpha=alpha,
        beta=beta
    )

    mu_1 = model_1.estimate_avg_outcome(
        data, y_scaler
    )

    mu_2 = model_2.estimate_avg_outcome(
        data, y_scaler
    )

    return {
        "mean_outcome_1": float(mu_1),
        "mean_outcome_2": float(mu_2),
        "ace": float(mu_1 - mu_2),
        "val_loss_1": float(val_loss_1),
        "val_loss_2": float(val_loss_2)
    }
