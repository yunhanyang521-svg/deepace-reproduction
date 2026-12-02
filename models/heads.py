import torch
import torch.nn as nn
import torch.nn.functional as F


class OutcomeHead(nn.Module):
    """Treatment-conditioned sequential outcome network."""

    def __init__(self, hidden_size, head_size):
        super().__init__()
        #对应作者的Qhat_1[t]
        self.fc1 = nn.Linear(
            hidden_size + 1,
            head_size
        )
        #对应作者的Qhat_2[t]
        self.fc2 = nn.Linear(head_size, 1)

        self.dropout = nn.Dropout(p=0)

    def forward(self, representation, treatment):

        # Combine history representation and current treatment.
        features = torch.cat(
            [representation, treatment.unsqueeze(-1)],
            dim=-1
        )

        features = F.elu(
            self.dropout(self.fc1(features))
        )

        return self.fc2(features).squeeze(-1)


class PropensityHead(nn.Module):
    """Estimate treatment probability from patient history."""

    def __init__(self, hidden_size, head_size):
        super().__init__()
        #对应作者的propnets_1[t]
        self.fc1 = nn.Linear(
            hidden_size,
            head_size
        )
        #对应作者的propnets_2[t]
        self.fc2 = nn.Linear(head_size, 1)

        self.dropout = nn.Dropout(p=0)

    def forward(self, representation):
        
        features = F.elu(
            self.dropout(self.fc1(representation))
        )

        logits = self.fc2(features).squeeze(-1)

        return torch.sigmoid(logits)
