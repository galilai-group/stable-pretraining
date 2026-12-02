"""Unit tests for RINCELoss."""

import math

import pytest
import torch
import torch.nn.functional as F

from stable_pretraining.losses.joint_embedding import RINCELoss


def _reference_loss(logits, targets, q, lam):
    pos = logits.gather(1, targets[:, None]).squeeze(1)
    delta = math.log(lam) + logits.logsumexp(dim=1) - pos
    return (torch.exp(q * pos) * torch.expm1(q * delta) / q).mean()


def _assert_loss_and_gradients(loss, expected, inputs, reference_inputs):
    loss.backward()
    expected.backward()
    assert loss.ndim == 0 and torch.isfinite(loss)
    torch.testing.assert_close(loss.double(), expected, rtol=3e-4, atol=1e-6)
    for value, ref in zip(inputs, reference_inputs):
        assert torch.isfinite(value.grad).all()
        # Scale the tolerance to each view's gradient so tiny norms or
        # magnitudes cannot turn a zero gradient into a passing result.
        torch.testing.assert_close(
            value.grad.double(),
            ref.grad,
            rtol=2e-3,
            atol=ref.grad.abs().max().item() * 2e-5,
        )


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
        "case,scale,temperature,q,lam",
        [
            ("large", 1e20, 0.5, 0.2, 0.01),
            ("small", 1e-10, 0.5, 1e-7, 2.0),
            ("near_identical", 1.0, 1 / 90, 1.0, 0.999),
            ("opposing", 1.0, 0.01, 0.5, 0.5),
            ("opposing", 1.0, 0.05, 1e-8, 1.0),
        ],
    )
    def test_extreme_inputs_match_double_precision(
        self, case, scale, temperature, q, lam
    ):
        first = torch.eye(3, dtype=torch.float32)
        if case == "opposing":
            # A very similar negative can make the old expm1 overflow
            # even though the opposing positive has a tiny exponential.
            first[1] = first[0] + 0.02 * first[1]
        other = 0.003 * first.roll(1, dims=1)
        second = -first + other if case == "opposing" else first + other
        z_i = (first * scale).requires_grad_()
        z_j = (second * scale).requires_grad_()
        a, b = (x.detach().double().requires_grad_() for x in (z_i, z_j))

        loss = RINCELoss(temperature, q, lam)(z_i, z_j)
        normalized = F.normalize(torch.cat((a, b)), dim=1)
        logits = (normalized @ normalized.T) / temperature
        rows = torch.arange(len(logits))
        partition = logits.masked_fill(
            torch.eye(len(logits), dtype=torch.bool), -torch.inf
        )
        expected = _reference_loss(partition, (rows + len(a)) % len(logits), q, lam)
        _assert_loss_and_gradients(loss, expected, (z_i, z_j), (a, b))

    @pytest.mark.parametrize("lam", [0.499999, 0.5, 0.500001])
    @pytest.mark.parametrize("q", [0.5, 1.0])
    def test_loss_and_gradients_at_zero_threshold(self, q, lam):
        # Equal cosine scores with opposite tangents give a zero loss at
        # lambda=0.5 without making the derivative zero.
        anchor = torch.tensor([[1.0, 0.0]], requires_grad=True)
        candidates = torch.tensor([[1.0, 0.0005], [1.0, -0.0005]], requires_grad=True)
        a, b = (x.detach().double().requires_grad_() for x in (anchor, candidates))
        targets = torch.tensor([0])
        temperature = q / 10

        loss = RINCELoss(temperature, q, lam)._compute(anchor, candidates, targets)
        logits = (F.normalize(a, dim=1) @ F.normalize(b, dim=1).T) / temperature
        expected = _reference_loss(logits, targets, q, lam)
        _assert_loss_and_gradients(loss, expected, (anchor, candidates), (a, b))
        assert loss.sign().item() == (2 * lam > 1) - (2 * lam < 1)
        assert torch.count_nonzero(anchor.grad)
        assert torch.count_nonzero(candidates.grad)

    def test_intermediate_cosine_gradient_can_exceed_float32(self):
        z_i = torch.tensor([[1.0, 0.0]], requires_grad=True)
        z_j = torch.tensor([[1.0, 0.0005]], requires_grad=True)
        a, b = (x.detach().double().requires_grad_() for x in (z_i, z_j))
        temperature, q, lam = 1 / 91, 1.0, 0.99
        cosine = (F.normalize(a, dim=1) * F.normalize(b, dim=1)).sum()
        # With a single pair, self-exclusion leaves only the positive.
        expected = _reference_loss(
            cosine.reshape(1, 1) / temperature, torch.tensor([0]), q, lam
        )
        limit = torch.finfo(torch.float32).max
        assert expected.detach().abs() < limit < expected.detach().abs() / temperature

        loss = RINCELoss(temperature, q, lam)(z_i, z_j)
        assert loss.dtype == torch.float32
        _assert_loss_and_gradients(loss, expected, (z_i, z_j), (a, b))

    def test_result_outside_float32_range_overflows(self):
        # Each positive has logit 200 and the two negatives have logit 0.
        expected = 1 - 0.5 * math.exp(200)
        assert expected < -torch.finfo(torch.float32).max
        embeddings = torch.eye(2, dtype=torch.float32)
        loss = RINCELoss(temperature=0.005, q=1.0, lam=0.5)(embeddings, embeddings)
        assert loss.dtype == torch.float32 and torch.isneginf(loss)
