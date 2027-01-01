"""Unit tests for RINCELoss."""

import pytest
import torch
import torch.nn.functional as F

from stable_pretraining.losses.joint_embedding import RINCELoss


@pytest.mark.unit
class TestRINCELoss:
    """Unit tests for the RINCE loss (single process)."""

    @pytest.mark.parametrize("q", [0.2, 0.5, 1.0])
    def test_loss_matches_reference(self, q):
        """Test RINCE against its analytical equation."""
        torch.manual_seed(42)

        z_i = torch.randn(4, 128)
        z_j = torch.randn(4, 128)

        loss_fn = RINCELoss(temperature=0.5, q=q, lam=0.5)
        actual = loss_fn(z_i, z_j)

        z = F.normalize(torch.cat([z_i, z_j], dim=0), dim=-1)
        logits = (z @ z.T) / 0.5
        logits.fill_diagonal_(-torch.inf)

        idx = torch.arange(8)
        pos = logits[idx, (idx + 4) % 8]

        expected = (
            ((0.5 * logits.exp().sum(dim=1)).pow(q) - pos.exp().pow(q)).div(q).mean()
        )

        assert actual.ndim == 0
        torch.testing.assert_close(actual, expected)

    def test_loss_gradients(self):
        """Test that RINCE produces finite loss and gradients."""
        torch.manual_seed(42)

        z_i = torch.randn(4, 128, requires_grad=True)
        z_j = torch.randn(4, 128, requires_grad=True)

        loss = RINCELoss()(z_i, z_j)
        loss.backward()

        assert torch.isfinite(loss).item()
        assert torch.isfinite(z_i.grad).all()
        assert torch.isfinite(z_j.grad).all()

    @pytest.mark.parametrize("lam", [0.01, 1.0, 2.0])
    def test_valid_lam(self, lam):
        loss_fn = RINCELoss(lam=lam)
        assert loss_fn.lam == lam

    @pytest.mark.parametrize(
        "scale,temperature,q,opposing",
        [
            (1e8, 0.5, 0.2, False),
            (1e-10, 0.5, 0.2, False),
            (1.0, 0.01, 0.5, True),
            (1.0, 0.05, 1e-8, True),
        ],
    )
    def test_extreme_inputs(self, scale, temperature, q, opposing):
        first = torch.eye(3)
        first[1] = first[0] + 0.02 * first[1]
        other = 0.003 * first.roll(1, dims=1)
        second = -first + other if opposing else first + other
        z_i = (first * scale).requires_grad_()
        z_j = (second * scale).requires_grad_()

        loss = RINCELoss(temperature=temperature, q=q, lam=0.5)(z_i, z_j)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(z_i.grad).all()
        assert torch.isfinite(z_j.grad).all()

        # Evaluate the original equation in FP64, where these exponents fit.
        a, b = (x.detach().double().requires_grad_() for x in (z_i, z_j))
        z = F.normalize(torch.cat((a, b)), dim=1)
        logits = (z @ z.T) / temperature
        rows = torch.arange(len(z))
        pos = logits[rows, (rows + len(a)) % len(z)]
        logits = logits.masked_fill(torch.eye(len(z), dtype=torch.bool), -torch.inf)
        expected = ((0.5 * logits.exp().sum(dim=1)).pow(q) - (q * pos).exp()) / q
        expected.mean().backward()

        torch.testing.assert_close(loss.double(), expected.mean(), rtol=3e-4, atol=1e-6)
        for actual, ref in ((z_i.grad, a.grad), (z_j.grad, b.grad)):
            torch.testing.assert_close(
                actual.double(), ref, rtol=2e-3, atol=ref.abs().max().item() * 2e-5
            )
