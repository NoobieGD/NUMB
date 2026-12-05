"""Causal decoder blocks with compact state for one-token generation."""

import torch
from torch import nn
from torch.nn import functional as F


def directml_recurrent(recurrent, sequence, state, lstm):
    """Run equivalent elementary cells when DirectML lacks fused RNN kernels."""
    layer_count, width = recurrent.num_layers, recurrent.hidden_size
    if state is None:
        hidden = sequence.new_zeros((layer_count, sequence.shape[0], width))
        cell = hidden if lstm else None
    elif lstm:
        hidden, cell = state
    else:
        hidden, cell = state, None
    states, cells = [], []
    for layer in range(layer_count):
        x_weight = getattr(recurrent, f"weight_ih_l{layer}")
        h_weight = getattr(recurrent, f"weight_hh_l{layer}")
        x_bias = getattr(recurrent, f"bias_ih_l{layer}")
        h_bias = getattr(recurrent, f"bias_hh_l{layer}")
        input_gates = F.linear(sequence, x_weight, x_bias).unbind(1)
        h = hidden[layer]
        c = cell[layer] if lstm else None
        out = []
        for projected in input_gates:
            rec = F.linear(h, h_weight, h_bias)
            if lstm:
                i, f, g, o = (projected + rec).chunk(4, dim=-1)
                c = f.sigmoid() * c + i.sigmoid() * g.tanh()
                h = o.sigmoid() * c.tanh()
            else:
                xr, xz, xn = projected.chunk(3, dim=-1)
                hr, hz, hn = rec.chunk(3, dim=-1)
                r, z = (xr + hr).sigmoid(), (xz + hz).sigmoid()
                n = (xn + r * hn).tanh()
                h = n + z * (h - n)
            out.append(h)
        states.append(h)
        if lstm:
            cells.append(c)
        sequence = torch.stack(out, dim=1)
        if layer + 1 < layer_count:
            sequence = F.dropout(sequence, p=recurrent.dropout, training=recurrent.training)
    hidden = torch.stack(states)
    return sequence, (hidden, torch.stack(cells)) if lstm else hidden


class CausalWave(nn.Module):
    def __init__(self, width, kernel, dilation):
        super().__init__()
        self.memory = (kernel - 1) * dilation
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, 2 * width, kernel, dilation=dilation)
        self.project = nn.Linear(width, width)

    def forward(self, sequence, state=None):
        incoming = self.norm(sequence).transpose(1, 2)
        if state is None:
            window = F.pad(incoming, (self.memory, 0))
        else:
            window = torch.cat((state, incoming), dim=-1)
        signal, gate = self.conv(window).transpose(1, 2).chunk(2, dim=-1)
        return sequence + self.project(signal.tanh() * gate.sigmoid()), window[:, :, -self.memory:]


class SelectiveState(nn.Module):
    """Input-conditioned diagonal recurrence using an associative prefix scan.

    This is a small state-space alternative, without the Mamba convolution,
    initialization recipe, or fused kernels.
    """

    def __init__(self, width, state_size):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.drive = nn.Linear(width, 2 * width)
        self.select = nn.Linear(width, 2 * state_size)
        self.time = nn.Linear(width, width)
        self.rate = nn.Parameter(torch.linspace(-2, 1, state_size).repeat(width, 1))
        self.skip = nn.Parameter(torch.ones(width))
        self.project = nn.Linear(width, width)

    def forward(self, sequence, state=None):
        normalized = self.norm(sequence)
        drive, gate = self.drive(normalized).chunk(2, dim=-1)
        incoming, readout = self.select(normalized).tanh().chunk(2, dim=-1)
        delta = self.time(normalized).sigmoid().unsqueeze(-1)
        decay = torch.exp(-delta * F.softplus(self.rate))
        update = (1 - decay) * drive.unsqueeze(-1) * incoming.unsqueeze(-2)
        if state is not None:
            first = update[:, :1] + decay[:, :1] * state.unsqueeze(1)
            update = torch.cat((first, update[:, 1:]), dim=1)
        # Compose consecutive affine steps: a2 * (a1 * state + b1) + b2.
        stride = 1
        while stride < update.shape[1]:
            update = torch.cat((update[:, :stride], update[:, stride:] + decay[:, stride:] * update[:, :-stride]), dim=1)
            decay = torch.cat((decay[:, :stride], decay[:, stride:] * decay[:, :-stride]), dim=1)
            stride *= 2
        mixed = (update * readout.unsqueeze(-2)).sum(-1) + drive * self.skip
        return sequence + self.project(mixed * gate.sigmoid()), update[:, -1]
