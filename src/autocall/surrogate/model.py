"""MLP surrogate for the two legs (A, K) of the worst-of autocall price.

Input: raw parameters (n, 6) in `data.FEATURES` order; rho is replaced by sqrt(1 - rho)
and every column is mapped affinely to [-1, 1] over the domain. Output: (n, 2) = [A, K].

The worst-of is sqrt(rho) M + sqrt(1 - rho) min_a e_a with E[min_a e_a] < 0, so prices
have a term linear in sqrt(1 - rho): a square-root singularity at rho = 1 that a smooth
network fits in sqrt(1 - rho) but not in rho. T enters as a number.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Architecture:
    n_inputs: int = 6
    width: int = 128
    depth: int = 4  # hidden layers
    activation: str = "SiLU"


RHO_COLUMN = 1


def network_features(x: torch.Tensor) -> torch.Tensor:
    rho = x[:, RHO_COLUMN : RHO_COLUMN + 1]
    return torch.cat([x[:, :RHO_COLUMN], torch.sqrt(torch.clamp(1.0 - rho, min=0.0)), x[:, RHO_COLUMN + 1 :]], dim=1)


class SurrogateMLP(nn.Module):
    def __init__(self, x_lo, x_hi, y_mean, y_std, arch: Architecture = Architecture()):
        super().__init__()
        self.arch = arch
        act = getattr(nn, arch.activation)
        layers: list[nn.Module] = []
        d = arch.n_inputs
        for _ in range(arch.depth):
            layers += [nn.Linear(d, arch.width), act()]
            d = arch.width
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers)
        f32 = lambda v: torch.as_tensor(np.asarray(v, dtype=np.float32))  # noqa: E731
        self.register_buffer("x_lo", f32(x_lo))
        self.register_buffer("x_hi", f32(x_hi))
        self.register_buffer("y_mean", f32(y_mean))
        self.register_buffer("y_std", f32(y_std))
        f = network_features(torch.stack([self.x_lo, self.x_hi]))
        self.register_buffer("f_lo", f.amin(dim=0))
        self.register_buffer("f_hi", f.amax(dim=0))

    def normalise(self, x: torch.Tensor) -> torch.Tensor:
        return 2.0 * (network_features(x) - self.f_lo) / (self.f_hi - self.f_lo) - 1.0

    def standardise(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.y_mean) / self.y_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.normalise(x)) * self.y_std + self.y_mean

    def price(self, x: torch.Tensor, coupon: torch.Tensor) -> torch.Tensor:
        ak = self(x)
        return ak[:, 0] + coupon * ak[:, 1]

    def coupon_for_price(self, x: torch.Tensor, target: float = 0.98) -> torch.Tensor:
        ak = self(x)
        return (target - ak[:, 0]) / ak[:, 1]


def save_surrogate(model: SurrogateMLP, directory: Path, metadata: dict) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    pt, js = directory / "model.pt", directory / "model.json"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, pt)
    info = {
        "architecture": asdict(model.arch),
        "input_normalisation": {
            "formula": "f = x with rho replaced by sqrt(1 - rho); z = 2 (f - f_lo) / (f_hi - f_lo) - 1",
            "x_lo": model.x_lo.tolist(),
            "x_hi": model.x_hi.tolist(),
            "f_lo": model.f_lo.tolist(),
            "f_hi": model.f_hi.tolist(),
        },
        "output_standardisation": {
            "formula": "[A, K] = net(z) * y_std + y_mean",
            "y_mean": model.y_mean.tolist(),
            "y_std": model.y_std.tolist(),
        },
        **metadata,
    }
    js.write_text(json.dumps(info, indent=2, sort_keys=True, default=float) + "\n")
    return pt, js


def load_surrogate(directory: Path, device: str = "cpu") -> tuple[SurrogateMLP, dict]:
    info = json.loads((Path(directory) / "model.json").read_text())
    model = SurrogateMLP(
        info["input_normalisation"]["x_lo"],
        info["input_normalisation"]["x_hi"],
        info["output_standardisation"]["y_mean"],
        info["output_standardisation"]["y_std"],
        Architecture(**info["architecture"]),
    )
    model.load_state_dict(torch.load(Path(directory) / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), info
