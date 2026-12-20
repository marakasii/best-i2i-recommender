"""Оценка Residual MLP по зафиксированным признакам и весам из Colab."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.delta = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                   nn.GELU(), nn.Dropout(.1), nn.Linear(width, width))

    def forward(self, x):
        return x + self.delta(x)


class ResidualEnsemble:
    def __init__(self, folder):
        folder = Path(folder)
        self.columns = json.loads((folder / "columns.json").read_text())
        params = json.loads((folder / "preprocessing.json").read_text())
        rank_idx = [i for i, col in enumerate(self.columns) if col.startswith("rank_")]
        if (params["rank_idx"] != rank_idx or params["transform"] != "signed_log1p"
                or params["input_dim"] != 2 * len(self.columns) + len(rank_idx)):
            raise ValueError("Несовместимая предобработка MLP")
        self.rank_idx = rank_idx
        self.mean = torch.tensor(params["mean"], dtype=torch.float32)
        self.std = torch.tensor(params["std"], dtype=torch.float32)
        ensemble = json.loads((folder / "extra_ensemble.json").read_text())
        if ensemble["reduction"] != "mean_logits":
            raise ValueError("Ожидается усреднение логитов")
        self.models = []
        for name in ensemble["members"]:
            model = nn.Sequential(nn.Linear(params["input_dim"], 128), ResidualBlock(128),
                                  ResidualBlock(128), nn.LayerNorm(128), nn.Linear(128, 1))
            model.load_state_dict(torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True))
            self.models.append(model.eval())
        if len(self.models) != 3:
            raise ValueError("Ожидаются три модели из 23.5")

    @torch.inference_mode()
    def predict(self, rows):
        raw = torch.from_numpy(rows[self.columns].to_numpy(dtype=np.float32, copy=True))
        ranks = raw[:, self.rank_idx]
        inverse = torch.where(ranks > 0, 1 / ranks, 0)
        values = raw.sign() * raw.abs().log1p()
        scaled = ((values - self.mean) / self.std).nan_to_num(nan=0.)
        x = torch.cat([scaled, values.isnan().float(), inverse], dim=1).half().float()
        return torch.stack([model(x) for model in self.models]).mean(0).flatten().numpy()
