"""Scratch-initialized LTX action projection modules."""

from __future__ import annotations

import torch
from torch import nn


class LTXActionTokenMLP(nn.Module):
    """Project action vectors into action-token hidden states."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, out_features)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(tensor)))


class LTXCategorySpecificLinear(nn.Module):
    """Per-dataset linear projection with batched category selection."""

    def __init__(
        self,
        num_categories: int,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if int(num_categories) <= 0:
            raise ValueError("num_categories must be positive")
        self.num_categories = int(num_categories)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(
            torch.empty(num_categories, out_features, in_features)
        )
        self.bias = (
            nn.Parameter(torch.empty(num_categories, out_features))
            if bias
            else None
        )
        self.reset_parameters()

    def reset_parameters(
        self,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        for weight in self.weight:
            nn.init.kaiming_uniform_(
                weight,
                a=5**0.5,
                generator=generator,
            )
        if self.bias is not None:
            bound = 1 / self.in_features**0.5
            nn.init.uniform_(
                self.bias,
                -bound,
                bound,
                generator=generator,
            )

    def forward(
        self,
        tensor: torch.Tensor,
        category_ids: torch.Tensor,
    ) -> torch.Tensor:
        squeeze = tensor.ndim == 2
        if squeeze:
            tensor = tensor.unsqueeze(1)
        if tensor.ndim != 3 or category_ids.ndim != 1:
            raise ValueError("Expected tensor [B,T,D] and category_ids [B]")
        ids = category_ids.to(device=tensor.device, dtype=torch.long)
        weight = self.weight.to(tensor).index_select(0, ids)
        output = torch.bmm(tensor, weight.transpose(1, 2))
        if self.bias is not None:
            output = output + self.bias.to(tensor).index_select(0, ids)[:, None]
        return output.squeeze(1) if squeeze else output


class LTXDatasetAwareTokenMLP(nn.Module):
    """Per-dataset input projection followed by a shared output projection."""

    def __init__(
        self,
        num_categories: int,
        in_features: int,
        hidden_features: int,
        out_features: int,
    ) -> None:
        super().__init__()
        self.dataset_fc1 = LTXCategorySpecificLinear(
            num_categories,
            in_features,
            hidden_features,
        )
        self.act = nn.GELU(approximate="tanh")
        self.shared_fc2 = nn.Linear(hidden_features, out_features)

    def forward(
        self,
        tensor: torch.Tensor,
        category_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.shared_fc2(
            self.act(self.dataset_fc1(tensor, category_ids))
        )


def initialize_partial_identity(linear: nn.Linear) -> None:
    """Initialize a rectangular bridge as a partial identity."""

    with torch.no_grad():
        linear.weight.zero_()
        diagonal = min(int(linear.in_features), int(linear.out_features))
        linear.weight[:diagonal, :diagonal].copy_(
            torch.eye(
                diagonal,
                device=linear.weight.device,
                dtype=linear.weight.dtype,
            )
        )
        if linear.bias is not None:
            linear.bias.zero_()
