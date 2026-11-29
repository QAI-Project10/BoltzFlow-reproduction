"""Differentiable CBM and listwise objective for frozen-policy training."""

from __future__ import annotations

import torch
from torch import nn


class ConditionalBoltzmannMachine(nn.Module):
    """Dense Eq. (3) energy over externally encoded condition and binary hidden state.

    The main paper does not specify tensor initialization or encoder architecture. This class
    initializes dense `Q` and `b` to zero and expects the caller to provide condition features.
    """

    def __init__(
        self, visible_dim: int, hidden_dim: int, *, dtype: torch.dtype = torch.float32
    ):
        super().__init__()
        if visible_dim < 1 or hidden_dim < 1:
            raise ValueError("visible_dim and hidden_dim must be positive")
        self.visible_dim = visible_dim
        self.hidden_dim = hidden_dim
        total = visible_dim + hidden_dim
        self.bias = nn.Parameter(torch.zeros(total, dtype=dtype))
        self.coupling = nn.Parameter(torch.zeros(total, total, dtype=dtype))

    def forward(self, condition: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if (
            condition.shape[-1] != self.visible_dim
            or hidden.shape[-1] != self.hidden_dim
        ):
            raise ValueError("condition or hidden state has incorrect final dimension")
        if torch.any((hidden != 0) & (hidden != 1)):
            raise ValueError("hidden states must be binary")
        leading_shape = torch.broadcast_shapes(condition.shape[:-1], hidden.shape[:-1])
        condition = condition.expand(*leading_shape, self.visible_dim)
        hidden = hidden.expand(*leading_shape, self.hidden_dim)
        x = torch.cat((condition, hidden), dim=-1)
        return -(x @ self.bias) - torch.einsum("...i,ij,...j->...", x, self.coupling, x)


def freeze_policy(policy: nn.Module) -> nn.Module:
    """Put a policy in inference mode and prevent policy-gradient updates."""
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
        parameter.grad = None
    return policy


def candidate_action_error(
    predicted: torch.Tensor, expert: torch.Tensor, modeled_dim: int
) -> torch.Tensor:
    """Per-candidate MSE over the modeled action dimensions (paper Eq. 8 context)."""
    if predicted.ndim != 4 or expert.ndim != 3 or predicted.shape[0] != expert.shape[0]:
        raise ValueError(
            "expected predicted [batch,candidate,horizon,action] and expert [batch,horizon,action]"
        )
    if (
        predicted.shape[2:] != expert.shape[1:]
        or not 1 <= modeled_dim <= expert.shape[-1]
    ):
        raise ValueError("action shapes do not match or modeled_dim is invalid")
    return (
        (predicted[..., :modeled_dim] - expert[:, None, :, :modeled_dim])
        .square()
        .mean(dim=(-1, -2))
    )


def listwise_loss_torch(
    energies: torch.Tensor,
    errors: torch.Tensor,
    temperature: float,
    *,
    epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable listwise cross-entropy; candidate errors are stop-gradient targets."""
    if energies.shape != errors.shape or energies.ndim < 1 or energies.shape[-1] < 2:
        raise ValueError(
            "energies and errors must match and contain at least two candidates"
        )
    if temperature <= 0 or epsilon <= 0:
        raise ValueError("temperature and epsilon must be positive")
    detached = errors.detach()
    standardized = (detached - detached.mean(dim=-1, keepdim=True)) / (
        detached.std(dim=-1, keepdim=True, correction=0) + epsilon
    )
    target = torch.softmax(-standardized / temperature, dim=-1)
    log_prediction = torch.log_softmax(-energies, dim=-1)
    prediction = log_prediction.exp()
    loss = -(target * log_prediction).sum(dim=-1).mean()
    return loss, target, prediction
