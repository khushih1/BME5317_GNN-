"""CNN baseline with no graph. It is a matched control for the DCRNN, designed for this study.
It is not one of Tang et al.'s baselines.

Same as the DCRNN:
  - Input: the same FFT clips, (batch, 12 time steps, 19 electrodes, 100 frequency bins).
  - Size: 2 layers with 64 units.
  - Readout (copied from Tang): a fully connected layer scores each electrode, and the
    maximum over the 19 electrodes gives one logit per clip.
  - forward(x, seq_lengths, supports), so the same training code runs every model.

Different from the DCRNN:
  - No graph. Each electrode is processed on its own with shared weights, so electrodes
    never exchange information. `supports` is accepted and ignored.
  - Two 1D convolutions (64 filters, kernel size 3) along time replace the recurrent
    layers. The output is averaged over the 12 time steps.

The model has about 32,000 parameters.
"""
import torch
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self, input_dim=100, hidden_dim=64, num_layers=2, kernel_size=3, dropout=0.0):
        super().__init__()
        layers = []
        for i in range(num_layers):
            layers += [nn.Conv1d(input_dim if i == 0 else hidden_dim, hidden_dim, kernel_size,
                                 padding=kernel_size // 2), nn.ReLU()]
        self.temporal = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden_dim, 1)     # readout as Tang
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x, seq_lengths=None, supports=None):
        b, t, n, f = x.shape                                 # (batch, 12, 19, 100)
        h = x.permute(0, 2, 3, 1).reshape(b * n, f, t)       # each electrode: freq = channels, time = length
        h = self.temporal(h).mean(dim=-1).view(b, n, -1)     # average over the 12 s -> (batch, 19, 64)
        logits = self.fc(self.relu(self.dropout(h)))         # as Tang
        pool_logits, _ = torch.max(logits, dim=1)            # max-pooling over nodes, as Tang
        return pool_logits.view(-1)
