"""Sanity check that torch autograd gives the analytic least-squares gradient."""

import torch


def test_least_squares_gradient():
    A, y = torch.randn(5, 3), torch.randn(5)
    w = torch.zeros(3, requires_grad=True)
    ((A @ w - y) ** 2).sum().backward()
    assert w.grad is not None
    assert torch.allclose(w.grad, 2 * A.T @ (A @ w.detach() - y))
