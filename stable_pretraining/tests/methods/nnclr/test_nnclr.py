from unittest.mock import Mock, patch
import pytest
import torch
from stable_pretraining.data.transforms import MultiViewTransform
from stable_pretraining.forward import nnclr


def create_batch():
    import stable_pretraining.data.transforms as transforms

    transfomrs_ = MultiViewTransform(
        transforms=[
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=90),
        ]
    )
    return transfomrs_({"image": torch.randn(8, 3, 32, 32), "label": torch.tensor([0])})


@pytest.mark.unit
class TestNNCLRUnit:
    """Unit tests for NNCLR components, following the SimCLR test style."""

    @patch("stable_pretraining.methods.nnclr.forward.find_or_create_queue_callback")
    @patch("stable_pretraining.methods.nnclr.forward.OnlineQueue")
    def test_nnclr_forward_with_queue(self, mock_online_queue, mock_find_queue):
        """Test the main NNCLR forward pass logic with a populated support set."""
        # Mock the components of the spt.Module
        mock_module = Mock()
        mock_module.training = True
        mock_module.backbone.return_value = torch.randn(8, 16)
        mock_module.projector.return_value = torch.randn(8, 8)
        mock_module.predictor.return_value = torch.randn(8, 8)
        mock_module.nnclr_loss.return_value = torch.tensor(0.5)
        mock_module.hparams.support_set_size = 100
        mock_module.hparams.projection_dim = 8
        mock_module.trainer = Mock()

        # Mock the queue to return a fake support set
        mock_support_set = torch.randn(100, 8)
        mock_online_queue._shared_queues.get.return_value.get.return_value = (
            mock_support_set
        )

        nnclr_forward_bound = nnclr.__get__(mock_module, type(mock_module))

        batch = create_batch()
        outputs = nnclr_forward_bound(batch, "train")

        assert mock_module.backbone.call_count == 2  # Called for both views
        assert mock_module.projector.call_count == 2  # Called for both views
        assert mock_module.predictor.call_count == 2  # Called for both views
        mock_module.nnclr_loss.assert_called()  # Called twice for symmetric loss
        assert "loss" in outputs
        assert "nnclr_support_set" in outputs

    @patch("stable_pretraining.methods.nnclr.forward.find_or_create_queue_callback")
    @patch("stable_pretraining.methods.nnclr.forward.OnlineQueue")
    def test_nnclr_forward_no_queue(self, mock_online_queue, mock_find_queue):
        """Test the fallback SimCLR logic when the support set is empty."""
        mock_module = Mock()
        mock_module.training = True
        mock_module.backbone.return_value = torch.randn(8, 16)
        mock_module.projector.return_value = torch.randn(8, 8)
        mock_module.nnclr_loss.return_value = torch.tensor(0.5)
        mock_module.hparams.support_set_size = 100
        mock_module.hparams.projection_dim = 8
        mock_module.trainer = Mock()

        # Mock the queue to return an empty support set
        mock_online_queue._shared_queues.get.return_value.get.return_value = (
            torch.tensor([])
        )

        nnclr_forward_bound = nnclr.__get__(mock_module, type(mock_module))

        batch = create_batch()

        outputs = nnclr_forward_bound(batch, "train")

        mock_module.predictor.assert_not_called()
        # Assert the loss was called once (SimCLR style)
        mock_module.nnclr_loss.assert_called_once()
        assert "loss" in outputs


def _nnclr_model(queue_length=6):
    import torch.nn as nn

    from stable_pretraining.methods import NNCLR

    torch.manual_seed(0)
    backbone = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    return NNCLR(
        encoder_name=backbone,
        projector_dims=(16, 8),
        predictor_hidden_dim=16,
        queue_length=queue_length,
        temperature=0.5,
    )


def _reference_nnclr_loss(model, view1, view2, support):
    """NNCLR loss of the class (own queue), recomputed by hand in float64."""
    import torch.nn.functional as F

    def ntxent(a, b):
        z = F.normalize(torch.cat([a, b]).double(), dim=-1)
        logits = z @ z.T / 0.5
        logits.fill_diagonal_(-torch.inf)
        n = len(a)
        target = torch.cat([torch.arange(n, 2 * n), torch.arange(n)])
        return F.cross_entropy(logits, target)

    def nearest(query, bank):
        sim = F.normalize(query, dim=-1) @ F.normalize(bank, dim=-1).T
        return bank[sim.argmax(dim=1)]

    z1 = model.projector(model.backbone(view1))
    z2 = model.projector(model.backbone(view2))
    p1, p2 = model.predictor(z1), model.predictor(z2)
    if len(support) < 2:
        target1, target2 = z1.detach(), z2.detach()
    else:
        target1, target2 = nearest(z1.detach(), support), nearest(z2.detach(), support)
    return (ntxent(p1, target2) + ntxent(p2, target1)) / 2


@pytest.mark.unit
def test_nnclr_class_uses_its_own_queue_without_trainer():
    """The NNCLR class trains outside a Trainer: no OnlineQueue callback needed."""
    import copy

    model = _nnclr_model().train()
    reference = copy.deepcopy(model)
    history = []  # every projection ever enqueued, oldest first
    g = torch.Generator().manual_seed(0)
    for step in range(3):  # covers the warm-up fallback and the queue wrap-around
        view1 = torch.randn(4, 3, 8, 8, generator=g)
        view2 = torch.randn(4, 3, 8, 8, generator=g)
        past = model.queue.get().clone()  # neighbours come from earlier batches only
        out = model(view1, view2)
        assert "nnclr_support_set" not in out
        with torch.no_grad():
            z1 = reference.projector(reference.backbone(view1))
        history.append(z1)
        support = torch.cat(history)[-6:]
        queue = model.queue.get()
        assert len(queue) == len(support)
        assert torch.cdist(queue, support).min(dim=1).values.max() < 1e-5
        expected = _reference_nnclr_loss(reference, view1, view2, past)
        torch.testing.assert_close(out.loss.double(), expected, rtol=1e-5, atol=1e-6)
        out.loss.backward()
        # Keep the reference in sync with the model's BatchNorm statistics.
        reference.load_state_dict(model.state_dict())


@pytest.mark.unit
def test_nnclr_class_eval_leaves_queue_untouched():
    model = _nnclr_model().eval()
    out = model(torch.randn(4, 3, 8, 8), torch.randn(4, 3, 8, 8))
    assert out.loss is None and out.embedding.shape == (8, 8)
    assert len(model.queue.get()) == 0
