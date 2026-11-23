"""Audio module. Input [batch,5,769] contains five raw LOCAL feature rows with log RMS last."""
import torch
from torch import nn

class VisibleEnergyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.segment = nn.Sequential(nn.Linear(769, 64), nn.ReLU(), nn.Linear(64, 6))
        self.segment.requires_grad_(False)
        self.register_buffer("mean", torch.zeros(769))
        self.register_buffer("std", torch.ones(769))
        self.contrast = nn.Linear(64, 6, bias=False)
        nn.init.zeros_(self.contrast.weight)

    @staticmethod
    def weights(log_rms):
        # Fixed unit scale = one natural-log RMS unit. No division by a five-sample SD.
        bounded = torch.tanh(log_rms - log_rms.mean(dim=1, keepdim=True))
        return bounded - bounded.mean(dim=1, keepdim=True)

    def describe(self, visible, permutation=None):
        if visible.ndim != 3 or visible.shape[1:] != (5, 769):
            raise ValueError("expected five visible local segments with 769 features each")
        x = (visible - self.mean) / self.std
        hidden = self.segment[1](self.segment[0](x))
        base = self.segment[2](hidden).mean(dim=1)
        weight = self.weights(visible[:, :, -1])
        if permutation is not None:
            weight = weight.gather(1, permutation)
        residual_features = (weight.unsqueeze(-1) * (hidden - hidden.mean(1, keepdim=True))).mean(1)
        return base, residual_features

    def forward(self, visible, permutation=None):
        base, features = self.describe(visible, permutation)
        return base + self.contrast(features)

    @classmethod
    def load(cls, checkpoint, device="cpu"):
        model = cls().to(device)
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        return model.eval()

