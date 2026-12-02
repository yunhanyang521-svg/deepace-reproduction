
import torch
import torch.nn as nn


class VariationalLSTM(nn.Module):
    """LSTM with time-shared variational dropout masks."""

    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers=1,
        dropout_rate=0.0
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.dropout_rate = dropout_rate

        # Build recurrent layers.
        self.lstm_layers = nn.ModuleList([
            nn.LSTMCell(
                input_size if i == 0 else hidden_size,
                hidden_size
            )
            for i in range(num_layers)
        ])

    def _sample_mask(self, reference):
        """Sample an inverted dropout mask."""

        keep_prob = 1.0 - self.dropout_rate

        mask = torch.full_like(
            reference,
            keep_prob
        )

        return torch.bernoulli(mask) / keep_prob

    def forward(self, x, init_states=None):
        #完整历史表示x
        for cell in self.lstm_layers:

            # Initialize hidden and cell states.
            if init_states is None:
                #最终隐藏状态h
                h = x.new_zeros(
                    x.size(0), self.hidden_size
                )

                #最终记忆状态c
                c = x.new_zeros(
                    x.size(0), self.hidden_size
                )
            else:
                h = init_states[0][0]
                c = init_states[1][0]

            # Sample masks once and reuse across time.
            output_mask = self._sample_mask(h)
            hidden_mask = self._sample_mask(h)
            cell_mask = self._sample_mask(c)

            outputs = []

            # Recurrent computation across patient history.
            for t in range(x.size(1)):

                h, c = cell(
                    x[:, t, :],
                    (h, c)
                )

                if cell.training:
                    output = h * output_mask
                    h = h * hidden_mask
                    c = c * cell_mask
                else:
                    output = h

                outputs.append(output)

            x = torch.stack(outputs, dim=1)

        return x, (
            h.unsqueeze(0),
            c.unsqueeze(0)
        )
