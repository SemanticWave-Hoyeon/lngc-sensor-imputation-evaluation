"""Gradient Reversal Layer (Ganin & Lempitsky 2015).

Forward: identity. Backward: multiplies upstream gradient by -lambda.
Used by AdversarialContextHead to push z_core *away* from predicting
vessel/mode (Plan v4.3 §5.10).
"""
from __future__ import annotations

import torch


class GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = float(lambda_)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x: torch.Tensor, lambda_: float = 1.0) -> torch.Tensor:
    return GradientReversalFn.apply(x, lambda_)
