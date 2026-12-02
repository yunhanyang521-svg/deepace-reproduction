import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoder import VariationalLSTM
from models.heads import OutcomeHead, PropensityHead

class TargetingLayer(nn.Module):
    """Sequential targeting using a learnable fluctuation parameter."""

    def __init__(self):
        super().__init__()
        #可学习参数
        self.epsilon = nn.Parameter(torch.zeros(1))
        

    def forward(self, q_hat, g_hat, a_data, a_int):

        T = q_hat.size(1)

        # Indicator of adherence to the intervention.
        adherence = (a_data == a_int.unsqueeze(0)).to(q_hat.dtype)

        # Cumulative inverse propensity products.
        # Preserve the original implementation's denominator.
        weights = torch.cumprod(
            adherence / g_hat,
            dim=1
        )

        # Reverse cumulative sums across treatment times.
        correction = -torch.flip(
            torch.cumsum(
                torch.flip(weights, dims=[1]),
                dim=1
            ),
            dims=[1]
        )

        # Targeted sequential outcome predictions.
        return q_hat + self.epsilon * correction

class DeepACE(nn.Module):
    """Independent implementation of the original DeepACE model."""

    def __init__(
        self,
        config,
        input_size,
        a_int,
        alpha=1,
        beta=1
    ):
        super().__init__()

        self.config = config
        self.a_int = np.asarray(a_int)
        self.alpha = alpha
        self.beta = beta
        self.T = len(self.a_int)
        self.tune_mode = False

        hidden_size = config["hidden_size_lstm"]
        body_size = config["hidden_size_body"]
        head_size = config["hidden_size_head"]

        # Shared recurrent history encoder.
        self.lstm = VariationalLSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            dropout_rate=config["dropout"]
        )

        # 保留原有辅助层
        # 参数初始化顺序
        self.body1 = nn.Linear(hidden_size, body_size)
        self.propnet_1 = nn.Linear(body_size, head_size)
        self.propnet_2 = nn.Linear(head_size, 1)

        self.q_heads = nn.ModuleList()
        self.g_heads = nn.ModuleList()

        self.target = TargetingLayer()

        # Time-specific outcome and propensity networks.
        for _ in range(self.T):
            self.q_heads.append(
                OutcomeHead(hidden_size, head_size)
            )
            self.g_heads.append(
                PropensityHead(hidden_size, head_size)
            )

    def format_input(self, data_torch):
        """Convert longitudinal data into model inputs."""

        T = data_torch.size(1)
        t = T - self.T

        # Final observed outcome.
        y_data = data_torch[:, -1, 0]

        # Observed treatments and covariates.
        a_data = data_torch[:, :, 1]
        x_data = data_torch[:, :, 2:]

        # Shift treatment history by one time step.
        a_previous = torch.zeros_like(a_data)
        a_previous[:, 1:] = a_data[:, :-1]

        # Treatment history is the first encoder feature.
        enc_input = torch.cat(
            [a_previous.unsqueeze(-1), x_data],
            dim=2
        )

        return enc_input, y_data, a_data[:, t:]

    def forward(self, input_fwd):

        x, _, a_data = input_fwd

        batch_size = x.size(0)

        a_int = torch.as_tensor(
            self.a_int,
            dtype=x.dtype,
            device=x.device
        )

        # Initialize recurrent states.
        h0 = x.new_zeros(
            1, batch_size, self.lstm.hidden_size
        )
        c0 = torch.zeros_like(h0)

        # Factual history representation.
        #双历史编码
        h_factual, _ = self.lstm(x, (h0, c0))

        # Intervention history representation.
        x_cf = x.detach().clone()
        x_cf[:, 0, 0] = 0
        x_cf[:, 1:, 0] = a_int[:-1]

        h_cf, _ = self.lstm(x_cf, (h0, c0))

        factual_predictions = []
        intervention_predictions = []
        propensity_predictions = []

        # Compute time-specific predictions.
        for t in range(self.T):

            g_t = self.g_heads[t](
                h_factual[:, t, :]
            )

            q_f_t = self.q_heads[t](
                h_factual[:, t, :],
                a_data[:, t]
            )

            q_cf_t = self.q_heads[t](
                h_cf[:, t, :],
                a_int[t].expand(batch_size)
            )

            propensity_predictions.append(g_t)
            factual_predictions.append(q_f_t)
            intervention_predictions.append(q_cf_t)

        g_hat = torch.stack(
            propensity_predictions, dim=1
        )

        q_hat_f = torch.stack(
            factual_predictions, dim=1
        )

        q_hat_cf = torch.stack(
            intervention_predictions, dim=1
        )

        # Apply targeting before stopping gradients.
        #梯度处理
        q_hat_eps = self.target(
            q_hat_cf,
            g_hat,
            a_data,
            a_int
        )

        return (
            q_hat_f,
            q_hat_eps,
            q_hat_cf.detach(),
            g_hat
        )
    
    def set_tune_mode(self, tune_mode):
        self.tune_mode = tune_mode

    def targeting_weight(self, epoch):
        """Compute the original epoch-dependent targeting weight."""

        if self.beta <= 0:
            return 0.0

        return 2.0 / (
            1.0 + np.exp(-10.0 * (epoch + 1))
        ) - 1.0

    def compute_loss(self, batch, epoch, validation=False):
        """Compute the training or validation objective."""

        inputs = self.format_input(batch)

        x, y_data, a_data = inputs

        q_f, q_eps, q_cf, g = self.forward(inputs)

        # Preserve the original targeting schedule.
        alpha = self.alpha
        beta = self.beta * self.targeting_weight(epoch)

        # Hyperparameter tuning uses outcome-only validation.
        if validation and self.tune_mode:
            alpha = 0.0
            beta = 0.0

        return obj_deepace(
            g,
            a_data,
            q_f,
            q_eps,
            q_cf,
            y_data,
            alpha,
            beta
        )

    def estimate_avg_outcome(
        self,
        d_train_seq,
        y_scaler=None,
        dropout=False
    ):
        """Estimate the mean outcome under the intervention."""

        self.train(dropout)

        data = torch.from_numpy(
            d_train_seq.astype(np.float32)
        )

        with torch.no_grad():

            inputs = self.format_input(data)

            _, q_eps, _, _ = self.forward(inputs)

            outcomes = q_eps.cpu().numpy()

        # Restore the original outcome scale.
        if y_scaler is not None:

            n, T = outcomes.shape

            outcomes = y_scaler.inverse_transform(
                outcomes.reshape(-1, 1)
            ).reshape(n, T)

        return np.mean(outcomes[:, 0])


def obj_deepace(
    a_hat,
    a_data,
    q_hat_f,
    q_hat_eps,
    q_hat_cf,
    y_data,
    alpha,
    beta
):
    """Compute the original DeepACE joint objective."""

    # Treatment prediction loss.
    treat_loss = F.binary_cross_entropy(
        a_hat,
        a_data,
        reduction="mean"
    )

    # Recursive factual outcome targets.
    q_targets = torch.cat(
        [
            q_hat_cf[:, 1:],
            y_data.unsqueeze(-1)
        ],
        dim=1
    )

    outcome_loss = (
        (q_hat_f - q_targets) ** 2
    ).mean()

    # Sequential targeting targets.
    targeted_targets = torch.cat(
        [
            q_hat_eps[:, 1:],
            y_data.unsqueeze(-1)
        ],
        dim=1
    )

    target_loss = (
        (q_hat_eps - targeted_targets) ** 2
    ).mean()

    # Joint optimization objective.
    total_loss = (
        outcome_loss
        + alpha * treat_loss
        + beta * target_loss
    )

    return (
        total_loss,
        outcome_loss,
        treat_loss,
        target_loss
    )
