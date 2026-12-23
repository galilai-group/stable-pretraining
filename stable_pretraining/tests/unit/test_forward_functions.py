"""Unit tests for all forward functions using benchmark transforms."""

import types

import pytest
import torch
import torch.nn as nn
from PIL import Image
from unittest.mock import Mock

import stable_pretraining as spt
from stable_pretraining import forward as forward_module
from stable_pretraining.data import transforms


def _create_dummy_pil_image(size=(224, 224)):
    """Create a dummy PIL image for testing."""
    return Image.new("RGB", size, color=(128, 128, 128))


def _simclr_transforms():
    return transforms.MultiViewTransform(
        [
            transforms.Compose(
                transforms.RGB(),
                transforms.RandomResizedCrop((224, 224), scale=(0.08, 1.0)),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8
                ),
                transforms.RandomGrayscale(p=0.2),
                transforms.PILGaussianBlur(p=1.0),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToImage(**spt.data.static.ImageNet),
            ),
            transforms.Compose(
                transforms.RGB(),
                transforms.RandomResizedCrop((224, 224), scale=(0.08, 1.0)),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8
                ),
                transforms.RandomGrayscale(p=0.2),
                transforms.PILGaussianBlur(p=0.1),
                transforms.RandomSolarize(threshold=128, p=0.2),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToImage(**spt.data.static.ImageNet),
            ),
        ]
    )


def _dino_transforms():
    return transforms.MultiViewTransform(
        {
            "global_1": transforms.Compose(
                transforms.RGB(),
                transforms.RandomResizedCrop((224, 224), scale=(0.4, 1.0)),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8
                ),
                transforms.RandomGrayscale(p=0.2),
                transforms.PILGaussianBlur(p=1.0),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToImage(**spt.data.static.ImageNet),
            ),
            "global_2": transforms.Compose(
                transforms.RGB(),
                transforms.RandomResizedCrop((224, 224), scale=(0.4, 1.0)),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8
                ),
                transforms.RandomGrayscale(p=0.2),
                transforms.PILGaussianBlur(p=0.1),
                transforms.RandomSolarize(threshold=128, p=0.2),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToImage(**spt.data.static.ImageNet),
            ),
            "local_1": transforms.Compose(
                transforms.RGB(),
                transforms.RandomResizedCrop((96, 96), scale=(0.05, 0.4)),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8
                ),
                transforms.RandomGrayscale(p=0.2),
                transforms.PILGaussianBlur(p=0.5),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToImage(**spt.data.static.ImageNet),
            ),
            "local_2": transforms.Compose(
                transforms.RGB(),
                transforms.RandomResizedCrop((96, 96), scale=(0.05, 0.4)),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8
                ),
                transforms.RandomGrayscale(p=0.2),
                transforms.PILGaussianBlur(p=0.5),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToImage(**spt.data.static.ImageNet),
            ),
        }
    )


def _poly_view_transforms(m):
    """M-view augmentation in the style of the SimCLR benchmark transforms."""
    return transforms.MultiViewTransform(
        [
            transforms.Compose(
                transforms.RGB(),
                transforms.RandomResizedCrop((224, 224), scale=(0.08, 1.0)),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1, p=0.8
                ),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToImage(**spt.data.static.ImageNet),
            )
            for _ in range(m)
        ]
    )


def _val_transform():
    """Validation transform used across benchmarks."""
    return transforms.Compose(
        transforms.RGB(),
        transforms.Resize((256, 256)),
        transforms.CenterCrop((224, 224)),
        transforms.ToImage(**spt.data.static.ImageNet),
    )


def _encoded_views(m, b, as_dict=False):
    """M views of B samples whose pixels all equal ``10 * sample + view``.

    Labels are ``100 + sample``, so every embedding row can be traced back to
    its sample and view and checked against its label.
    """
    views = [
        {
            "image": (10.0 * torch.arange(b) + v).view(b, 1, 1, 1).repeat(1, 3, 4, 4),
            "label": 100 + torch.arange(b),
        }
        for v in range(m)
    ]
    if as_dict:
        return {f"view_{v}": view for v, view in enumerate(views)}
    return {"views": views}


def _poly_view_mock_module(training=True):
    """Mock module whose backbone returns each image's pixel value as ``[B, 2]``."""
    module = Mock()
    module.backbone = lambda x: x.flatten(1)[:, :2]
    module.projector = lambda x: torch.cat([x, x], dim=1)
    module.poly_view_loss = Mock(return_value=torch.tensor(0.5))
    module.training = training
    module.log = Mock()
    return module


@pytest.mark.unit
class TestForwardFunctionsWithBenchmarkTransforms:
    """Test forward functions with actual benchmark transforms."""

    def test_simclr_forward_with_benchmark_transforms(self):
        """Test simclr with transforms from simclr-resnet50.py benchmark."""
        # Create sample
        sample = {"image": _create_dummy_pil_image(), "label": torch.tensor([0])}

        # Apply transform
        transform = _simclr_transforms()
        batch = transform(sample)

        # Create minimal module
        module = Mock()
        module.backbone = lambda x: torch.randn(x.shape[0], 512)
        module.projector = lambda x: torch.randn(x.shape[0], 128)
        module.simclr_loss = Mock(return_value=torch.tensor(0.5))
        module.training = True
        module.log = Mock()

        # Forward pass
        result = forward_module.simclr(module, batch, "train")

        # Verify
        assert "embedding" in result
        assert "loss" in result
        assert "label" in result

    def test_simclr_forward_validation(self):
        """Test simclr with validation transform."""
        sample = {"image": _create_dummy_pil_image(), "label": torch.tensor(0)}

        # Apply val transform
        transform = _val_transform()
        batch = transform(sample)

        # Create module
        module = Mock()
        module.backbone = lambda x: torch.randn(x.shape[0], 512)
        module.training = False

        # Forward pass
        result = forward_module.simclr(module, batch, "val")

        assert "embedding" in result
        assert "label" in result
        assert "loss" not in result

    def test_byol_forward_with_benchmark_transforms(self):
        """Test byol with SimCLR-style transforms (2 views)."""
        sample = {"image": _create_dummy_pil_image(), "label": torch.tensor([0])}

        transform = _simclr_transforms()
        batch = transform(sample)

        # Create module with teacher-student wrappers
        module = Mock()
        module.backbone = Mock()
        module.backbone.forward_student = lambda x: torch.randn(x.shape[0], 512)
        module.backbone.forward_teacher = lambda x: torch.randn(x.shape[0], 512)
        module.projector = Mock()
        module.projector.forward_student = lambda x: torch.randn(x.shape[0], 128)
        module.projector.forward_teacher = lambda x: torch.randn(x.shape[0], 128)
        module.predictor = lambda x: torch.randn(x.shape[0], 128)
        module.byol_loss = Mock(return_value=torch.tensor(0.3))
        module.training = True
        module.log = Mock()

        result = forward_module.byol(module, batch, "train")

        assert "embedding" in result
        assert "loss" in result

    def test_resa_forward_with_benchmark_transforms(self):
        """Test resa with SimCLR-style transforms (2 views) and the real loss."""
        sample = {"image": _create_dummy_pil_image(), "label": torch.tensor([0])}

        transform = _simclr_transforms()
        batch = transform(sample)

        # Create module with teacher-student wrappers
        module = Mock()
        module.backbone = Mock()
        module.backbone.forward_student = lambda x: torch.randn(x.shape[0], 512)
        module.backbone.forward_teacher = lambda x: torch.randn(x.shape[0], 512)
        module.projector = Mock()
        module.projector.forward_student = lambda x: torch.randn(x.shape[0], 128)
        module.projector.forward_teacher = lambda x: torch.randn(x.shape[0], 128)
        module.resa_loss = spt.losses.ReSALoss()
        module.training = True
        module.log = Mock()

        result = forward_module.resa(module, batch, "train")

        assert "embedding" in result
        assert torch.isfinite(result["loss"])
        assert "resa_assignment" in result

    def test_vicreg_forward_with_benchmark_transforms(self):
        """Test vicreg with benchmark transforms."""
        sample = {"image": _create_dummy_pil_image()}

        transform = _simclr_transforms()
        batch = transform(sample)

        module = Mock()
        module.backbone = lambda x: torch.randn(x.shape[0], 512)
        module.projector = lambda x: torch.randn(x.shape[0], 8192)
        module.vicreg_loss = Mock(return_value=torch.tensor(0.4))
        module.training = True
        module.log = Mock()

        result = forward_module.vicreg(module, batch, "train")

        assert "embedding" in result
        assert "loss" in result

    def test_vibcreg_forward_with_benchmark_transforms(self):
        """Test vibcreg with benchmark transforms."""
        sample = {"image": _create_dummy_pil_image()}

        transform = _simclr_transforms()
        batch = transform(sample)

        module = Mock()
        module.backbone = lambda x: torch.randn(x.shape[0], 512)
        module.projector = lambda x: torch.randn(x.shape[0], 2048)
        module.vibcreg_loss = Mock(return_value=torch.tensor(0.4))
        module.training = True
        module.log = Mock()

        result = forward_module.vibcreg(module, batch, "train")

        assert "embedding" in result
        assert "loss" in result
        module.vibcreg_loss.assert_called_once()

    def test_barlow_twins_forward_with_benchmark_transforms(self):
        """Test barlow_twins with benchmark transforms."""
        sample = {"image": _create_dummy_pil_image()}

        transform = _simclr_transforms()
        batch = transform(sample)

        module = Mock()
        module.backbone = lambda x: torch.randn(x.shape[0], 512)
        module.projector = lambda x: torch.randn(x.shape[0], 8192)
        module.barlow_loss = Mock(return_value=torch.tensor(0.6))
        module.training = True
        module.log = Mock()

        result = forward_module.barlow_twins(module, batch, "train")

        assert "embedding" in result
        assert "loss" in result

    def test_swav_forward_with_benchmark_transforms(self):
        """Test swav with benchmark transforms."""
        sample = {"image": _create_dummy_pil_image()}

        transform = _simclr_transforms()
        batch = transform(sample)

        module = Mock()
        module.backbone = lambda x: torch.randn(x.shape[0], 512)
        module.projector = lambda x: torch.randn(x.shape[0], 128)
        module.prototypes = nn.Linear(128, 3000, bias=False)
        module.swav_loss = Mock(return_value=torch.tensor(0.7))
        module.training = True
        module.log = Mock()
        module.use_queue = False

        result = forward_module.swav_joint(module, batch, "train")

        assert "embedding" in result
        assert "loss" in result

    def test_twist_forward_with_benchmark_transforms(self):
        """Test twist with benchmark transforms."""
        sample = {"image": _create_dummy_pil_image()}

        transform = _simclr_transforms()
        batch = transform(sample)

        module = Mock()
        module.backbone = lambda x: torch.randn(x.shape[0], 512)
        module.projector = lambda x: torch.randn(x.shape[0], 64)
        module.twist_loss = spt.losses.TWISTLoss()
        module.training = True
        module.log = Mock()

        result = forward_module.twist(module, batch, "train")

        assert "embedding" in result
        assert "loss" in result

    def test_nnclr_forward_with_benchmark_transforms(self):
        """Test nnclr with benchmark transforms."""
        sample = {"image": _create_dummy_pil_image()}

        transform = _simclr_transforms()
        batch = transform(sample)

        module = Mock()
        module.backbone = lambda x: torch.randn(x.shape[0], 512)
        module.projector = lambda x: torch.randn(x.shape[0], 256)
        module.predictor = lambda x: torch.randn(x.shape[0], 256)
        module.nnclr_loss = Mock(return_value=torch.tensor(0.5))
        module.training = True
        module.log = Mock()
        module.hparams = Mock()
        module.hparams.support_set_size = 1000
        module.hparams.projection_dim = 256
        module.trainer = Mock()

        # Mock queue callback with empty queue
        module._nnclr_queue_callback = Mock()
        module._nnclr_queue_callback.key = "nnclr_support_set"
        spt.callbacks.queue.OnlineQueue._shared_queues = {
            "nnclr_support_set": Mock(get=Mock(return_value=torch.empty(0, 256)))
        }

        result = forward_module.nnclr(module, batch, "train")

        assert "embedding" in result
        assert "loss" in result

    def test_dino_forward_with_benchmark_transforms(self):
        """Test dino with transforms from dino-resnet18.py benchmark."""
        sample = {"image": _create_dummy_pil_image()}

        # Apply DINO multi-crop transform
        transform = _dino_transforms()
        batch = transform(sample)

        # Verify batch structure
        assert "global_1" in batch
        assert "global_2" in batch
        assert "local_1" in batch
        assert "local_2" in batch

        # Add batch dimension to all images
        for key in batch:
            if "image" in batch[key]:
                batch[key]["image"] = batch[key]["image"].unsqueeze(0)

        # Create module with teacher-student wrappers
        module = Mock()

        # Mock backbone that returns ViT-style output
        class MockViTOutput:
            def __init__(self, batch_size):
                self.last_hidden_state = torch.randn(batch_size, 197, 192)

            def __getitem__(self, idx):
                return self.last_hidden_state[idx]

        def mock_vit_forward(images, interpolate_pos_encoding=False):
            batch_size = images.shape[0]
            return MockViTOutput(batch_size)

        module.backbone = Mock()
        module.backbone.forward_teacher = mock_vit_forward
        module.backbone.forward_student = mock_vit_forward

        # Mock projector
        module.projector = Mock()
        module.projector.forward_teacher = lambda x: torch.randn(x.shape[0], 65536)
        module.projector.forward_student = lambda x: torch.randn(x.shape[0], 65536)

        # Mock loss
        module.dino_loss = Mock()
        module.dino_loss.softmax_center_teacher = Mock(
            return_value=torch.randn(2, 1, 65536)
        )
        module.dino_loss.return_value = torch.tensor(0.8)
        module.dino_loss.update_center = Mock()

        module.training = True
        module.log = Mock()
        module.current_epoch = 10
        module.temperature_teacher = 0.07
        module.warmup_epochs_temperature_teacher = 50
        module.warmup_temperature_teacher = 0.04

        # Forward pass
        result = forward_module.dino(module, batch, "train")

        # Verify
        assert "embedding" in result
        assert "loss" in result

    def test_dino_forward_validation(self):
        """Test dino with validation transform."""
        sample = {"image": _create_dummy_pil_image()}

        transform = _val_transform()
        batch = transform(sample)

        # Add batch dimension
        batch["image"] = batch["image"].unsqueeze(0)

        # Create module
        class MockViTOutput:
            def __init__(self, batch_size):
                self.last_hidden_state = torch.randn(batch_size, 197, 192)

            def __getitem__(self, idx):
                return self.last_hidden_state[idx]

        def mock_vit_forward(images):
            return MockViTOutput(images.shape[0])

        module = Mock()
        module.backbone = Mock()
        module.backbone.forward_teacher = mock_vit_forward
        module.training = False

        result = forward_module.dino(module, batch, "val")

        assert "embedding" in result
        assert "loss" not in result

    def test_dino_forward_raises_on_missing_global_keys(self):
        """Test that DINO raises error when dict lacks 'global' in keys."""
        module = Mock()
        module.training = True

        # Test: Dict views without 'global' in keys
        batch_with_dict_views = {
            "views": {
                "view1": {"image": torch.randn(1, 3, 224, 224)},
                "view2": {"image": torch.randn(1, 3, 224, 224)},
            }
        }

        with pytest.raises(ValueError):
            forward_module.dino(module, batch_with_dict_views, "train")

    def test_dino_forward_raises_on_list_views(self):
        """Test that DINO raises error when given list of views (implicit assumption removed)."""
        module = Mock()
        module.training = True

        # Test: List of views (should raise error requiring explicit dict format)
        batch_with_list_views = {
            "views": [
                {"image": torch.randn(1, 3, 224, 224)},
                {"image": torch.randn(1, 3, 224, 224)},
                {"image": torch.randn(1, 3, 96, 96)},
                {"image": torch.randn(1, 3, 96, 96)},
            ]
        }

        with pytest.raises(ValueError):
            forward_module.dino(module, batch_with_list_views, "train")

    def test_dinov2_forward_raises_on_list_views(self):
        """Test that DINOv2 raises error when given list of views."""
        module = Mock()
        module.training = True

        batch_with_list_views = {
            "views": [
                {"image": torch.randn(1, 3, 224, 224)},
                {"image": torch.randn(1, 3, 224, 224)},
            ]
        }

        with pytest.raises(ValueError):
            forward_module.dinov2_hf(module, batch_with_list_views, "train")

    def test_supervised_forward(self):
        """Test supervised with validation transform."""
        sample = {"image": _create_dummy_pil_image(), "label": torch.tensor(0)}

        transform = _val_transform()
        batch = transform(sample)

        # Add batch dimension to image
        batch["image"] = batch["image"].unsqueeze(0)
        batch["label"] = batch["label"].unsqueeze(0)

        module = Mock()
        module.backbone = lambda x: torch.randn(x.shape[0], 512)
        module.classifier = nn.Linear(512, 10)
        module.supervised_loss = nn.CrossEntropyLoss()
        module.log = Mock()

        result = forward_module.supervised(module, batch, "train")

        assert "embedding" in result
        assert "logits" in result
        assert "loss" in result

    def test_siglip(self):
        """Test siglip forward with a paired image-text batch."""
        torch.manual_seed(0)
        batch = {
            "image": torch.randn(2, 3, 224, 224),
            "tokenized_prompt": torch.ones(2, 8, dtype=torch.long),
            "attention_mask": torch.ones(2, 8, dtype=torch.long),
        }
        image_embeds = torch.randn(2, 16)
        text_embeds = torch.randn(2, 16)

        module = Mock()
        module.vision_model = Mock(
            return_value=types.SimpleNamespace(image_embeds=image_embeds)
        )
        module.text_model = Mock(
            return_value=types.SimpleNamespace(text_embeds=text_embeds)
        )
        module.siglip_loss = Mock(return_value=torch.tensor(0.5))
        module.training = True
        module.log = Mock()

        result = forward_module.siglip(module, batch, "fit")

        module.vision_model.assert_called_once_with(batch["image"])
        module.text_model.assert_called_once_with(
            batch["tokenized_prompt"], attention_mask=batch["attention_mask"]
        )
        module.siglip_loss.assert_called_once()
        assert result["loss"] == 0.5
        assert torch.equal(result["embedding"], image_embeds)
        assert result["image_embeds"].shape == image_embeds.shape
        assert result["text_embeds"].shape == text_embeds.shape
        assert torch.allclose(result["image_embeds"].norm(dim=-1), torch.ones(2))
        assert torch.allclose(result["text_embeds"].norm(dim=-1), torch.ones(2))

    def test_siglip_accepts_pooler_outputs_and_tensors(self):
        """Encoders may return HF pooler outputs or plain tensors; no mask is optional."""
        batch = {
            "image": torch.randn(2, 3, 224, 224),
            "tokenized_prompt": torch.ones(2, 8, dtype=torch.long),
        }

        module = Mock()
        module.vision_model = Mock(
            return_value=types.SimpleNamespace(pooler_output=torch.randn(2, 16))
        )
        module.text_model = Mock(return_value=torch.randn(2, 16))
        module.siglip_loss = Mock(return_value=torch.tensor(0.5))
        module.training = True
        module.log = Mock()

        result = forward_module.siglip(module, batch, "fit")

        module.text_model.assert_called_once_with(batch["tokenized_prompt"])
        assert "loss" in result

    def test_siglip_logs_validation_loss(self):
        """Validation computes and logs the loss; predict skips it."""
        batch = {
            "image": torch.randn(2, 3, 224, 224),
            "tokenized_prompt": torch.ones(2, 8, dtype=torch.long),
        }
        module = Mock()
        module.vision_model = Mock(return_value=torch.randn(2, 16))
        module.text_model = Mock(return_value=torch.randn(2, 16))
        module.siglip_loss = Mock(return_value=torch.tensor(0.5))
        module.training = False
        module.log = Mock()

        result = forward_module.siglip(module, batch, "validate")
        assert "loss" in result
        assert module.log.call_args.args[0] == "validate/loss"

        result = forward_module.siglip(module, batch, "predict")
        assert "loss" not in result


@pytest.mark.unit
class TestPolyViewForward:
    """Tests for the ``poly_view`` forward function."""

    # --- Input: what the data pipeline produces ---

    def test_train_with_benchmark_transforms(self):
        sample = {"image": _create_dummy_pil_image(), "label": torch.tensor([0])}
        batch = _poly_view_transforms(4)(sample)
        module = _poly_view_mock_module()

        result = forward_module.poly_view(module, batch, "train")

        assert {"embedding", "loss", "label"} <= result.keys()
        module.poly_view_loss.assert_called_once()
        assert len(module.poly_view_loss.call_args.args[0]) == 4

    def test_fewer_than_two_views_raises(self):
        module = _poly_view_mock_module()

        with pytest.raises(ValueError, match="at least 2 views"):
            forward_module.poly_view(module, _encoded_views(1, 3), "train")

    # --- Loss: how the loss is computed through the forward function ---

    @pytest.mark.parametrize("m", [3, 8])
    def test_all_views_reach_loss(self, m):
        module = _poly_view_mock_module()

        forward_module.poly_view(module, _encoded_views(m, 2), "train")

        assert len(module.poly_view_loss.call_args.args[0]) == m

    @pytest.mark.parametrize(
        "loss",
        [
            pytest.param(
                spt.losses.PVCLoss(0.5, aggregation="geometric"), id="geometric"
            ),
            pytest.param(
                spt.losses.PVCLoss(0.5, aggregation="arithmetic"), id="arithmetic"
            ),
            pytest.param(spt.losses.SufficientStatisticsLoss(0.5), id="suff_stats"),
        ],
    )
    def test_two_views_match_simclr(self, loss):
        # No BatchNorm here: poly_view encodes all views in one backbone call
        # (as SimCLR's reference implementation does,
        # https://github.com/google-research/simclr/blob/master/tf2/model.py),
        # while simclr encodes each view separately, so with BatchNorm the
        # two would normalize differently and not match.
        torch.manual_seed(0)
        module = Mock()
        module.backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 16))
        module.projector = nn.Linear(16, 8)
        module.poly_view_loss = loss
        module.simclr_loss = spt.losses.NTXEntLoss(temperature=0.5)
        module.training = True
        module.log = Mock()
        batch = {
            "views": [
                {"image": torch.randn(6, 3, 4, 4), "label": torch.arange(6)}
                for _ in range(2)
            ]
        }

        poly = forward_module.poly_view(module, batch, "train")
        simclr = forward_module.simclr(module, batch, "train")

        torch.testing.assert_close(poly["loss"], simclr["loss"])
        torch.testing.assert_close(poly["embedding"], simclr["embedding"])

    # --- Encoding: one backbone call over all views ---

    def test_single_backbone_call(self):
        module = _poly_view_mock_module()
        backbone = module.backbone
        module.backbone = Mock(side_effect=backbone)

        forward_module.poly_view(module, _encoded_views(4, 3), "train")

        module.backbone.assert_called_once()
        assert module.backbone.call_args.args[0].shape[0] == 4 * 3

    def test_batchnorm_normalizes_over_all_views(self):
        # The paper (Algorithm 1) encodes all views in one net() call, so
        # BatchNorm statistics span every view. Per-view calls would give
        # each view's B samples their own statistics.
        torch.manual_seed(0)
        module = Mock()
        module.backbone = nn.Sequential(
            nn.Flatten(), nn.Linear(3 * 4 * 4, 16), nn.BatchNorm1d(16)
        )
        module.projector = nn.Linear(16, 8)
        module.poly_view_loss = spt.losses.PVCLoss(temperature=0.5)
        module.training = True
        module.log = Mock()
        batch = {
            "views": [
                {"image": torch.randn(5, 3, 4, 4) + v, "label": torch.arange(5)}
                for v in range(3)
            ]
        }

        result = forward_module.poly_view(module, batch, "train")

        joint = module.backbone(torch.cat([v["image"] for v in batch["views"]]))
        per_view = torch.cat([module.backbone(v["image"]) for v in batch["views"]])
        torch.testing.assert_close(result["embedding"], joint)
        assert not torch.allclose(result["embedding"], per_view)

    def test_mismatched_view_shapes_raise(self):
        module = _poly_view_mock_module()
        batch = _encoded_views(3, 2)
        batch["views"][1]["image"] = torch.zeros(2, 3, 8, 8)

        with pytest.raises(ValueError, match="same shape"):
            forward_module.poly_view(module, batch, "train")

    # --- Output: what callbacks receive ---

    def test_train_output_shapes(self):
        m, b = 4, 3
        module = _poly_view_mock_module()

        result = forward_module.poly_view(module, _encoded_views(m, b), "train")

        assert result["embedding"].shape == (m * b, 2)
        assert result["label"].shape == (m * b,)
        projections = module.poly_view_loss.call_args.args[0]
        assert [p.shape for p in projections] == [(b, 4)] * m

    @pytest.mark.parametrize("as_dict", [False, True], ids=["list", "dict"])
    def test_labels_align_with_embeddings(self, as_dict):
        # OnlineProbe pairs embedding[r] with label[r]; a misordering would
        # silently degrade probe accuracy instead of raising.
        m, b = 4, 3
        module = _poly_view_mock_module()

        batch = _encoded_views(m, b, as_dict)
        result = forward_module.poly_view(module, batch, "train")

        code = result["embedding"][:, 0].long()
        sample, view = code // 10, code % 10
        assert torch.equal(result["label"], 100 + sample)
        rows = torch.arange(m * b)
        assert torch.equal(sample, rows % b), "embeddings must be view-major"
        assert torch.equal(view, rows // b), "embeddings must be view-major"

    def test_logs_train_loss(self):
        module = _poly_view_mock_module()

        result = forward_module.poly_view(module, _encoded_views(4, 3), "train")

        module.log.assert_called_once()
        assert module.log.call_args.args[0] == "train/loss"
        assert module.log.call_args.args[1] is result["loss"]

    # --- Modes: training vs evaluation ---

    def test_validation_single_view(self):
        sample = {"image": _create_dummy_pil_image(), "label": torch.tensor(0)}
        batch = _val_transform()(sample)
        module = _poly_view_mock_module(training=False)

        result = forward_module.poly_view(module, batch, "val")

        assert "embedding" in result
        assert "label" in result
        assert "loss" not in result
        module.poly_view_loss.assert_not_called()

    def test_multiview_eval_mode_has_no_loss(self):
        module = _poly_view_mock_module(training=False)

        result = forward_module.poly_view(module, _encoded_views(4, 3), "val")

        assert result["embedding"].shape == (12, 2)
        assert "loss" not in result
        module.poly_view_loss.assert_not_called()
        module.log.assert_not_called()

    # --- Integration: inside a real spt.Module ---

    def test_through_spt_module(self):
        # A Mock answers any attribute name, so only a real Module checks that
        # the forward function reads the attributes users actually pass in.
        torch.manual_seed(0)
        module = spt.Module(
            forward=forward_module.poly_view,
            backbone=nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 16)),
            projector=nn.Linear(16, 8),
            poly_view_loss=spt.losses.PVCLoss(temperature=0.5),
        )
        module.train()
        batch = {
            "views": [
                {"image": torch.randn(4, 3, 4, 4), "label": torch.arange(4)}
                for _ in range(3)
            ]
        }

        result = module(batch, stage="fit")

        assert result["embedding"].shape == (12, 16)
        assert result["loss"].ndim == 0 and torch.isfinite(result["loss"])
        result["loss"].backward()
        assert module.backbone[1].weight.grad.abs().sum() > 0


@pytest.mark.unit
def test_named_views_ignore_injected_metadata():
    """``batch_idx`` injected by ``Module.training_step`` is not a view."""
    views = [{"image": torch.randn(2, 3, 8, 8)} for _ in range(2)]
    batch = {"view_0": views[0], "view_1": views[1], "batch_idx": 3}

    assert forward_module._get_views_list(batch) == views


# ---------------------------------------------------------------------------
# EquiMod: three-view forward function
# ---------------------------------------------------------------------------


def _equimod_transforms():
    """[un-augmented, augmented, augmented] CIFAR-style pipelines."""

    def augmented():
        return transforms.Compose(
            transforms.RGB(),
            transforms.RandomResizedCrop((32, 32), scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToImage(**spt.data.static.CIFAR10),
        )

    original = transforms.Compose(
        transforms.RGB(), transforms.ToImage(**spt.data.static.CIFAR10)
    )
    return transforms.MultiViewTransform([original, augmented(), augmented()])


def _equimod_batch(n: int = 4):
    """Collated three-view training batch, as the DataLoader delivers it."""
    torch.manual_seed(0)
    transform = _equimod_transforms()
    samples = [
        transform({"image": _create_dummy_pil_image((32, 32)), "label": i % 10})
        for i in range(n)
    ]
    return torch.utils.data.default_collate(samples)


def _equimod_module(embed_dim: int = 16):
    """A small EquiMod: the method class, whose forward is ``forward.equimod``."""
    from stable_pretraining.methods import EquiMod

    torch.manual_seed(0)
    encoder = nn.Sequential(
        nn.Conv2d(3, embed_dim, kernel_size=3, stride=2),
        nn.BatchNorm2d(embed_dim),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )
    return EquiMod(
        encoder_name=encoder,
        projector_dims=(32, 8),
        equi_projector_dims=(32, 8),
        param_projector_dims=(8,),
    )


@pytest.mark.unit
class TestEquiModForward:
    """forward.equimod on a composable Module and on the EquiMod class."""

    def test_training_batch_with_benchmark_transforms(self):
        from stable_pretraining.methods.equimod import EquivarianceModule

        batch = _equimod_batch(n=4)
        module = Mock()
        module.backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 16))
        module.projector = nn.Linear(16, 8)
        module.simclr_loss = spt.losses.NTXEntLoss(temperature=0.5)
        module.equi = EquivarianceModule(
            16, projector_dims=(16, 8), param_projector_dims=(8,)
        )
        module.equi_loss = spt.losses.NTXEntLoss(temperature=0.2)
        module.training = True
        module.log = Mock()

        result = forward_module.equimod(module, batch, "fit")

        assert result["embedding"].shape == (8, 16)  # two augmented views
        _, v1, v2 = batch["views"]
        assert torch.equal(result["label"], torch.cat([v1["label"], v2["label"]]))
        assert torch.isfinite(result["loss"])
        logged = {call.args[0] for call in module.log.call_args_list}
        assert logged == {"fit/inv", "fit/equi", "fit/equi_gain", "fit/loss"}

    def test_loss_weight_and_param_keys_are_honoured(self):
        from stable_pretraining.methods.equimod import EquivarianceModule

        def augmented_with_blur():
            return transforms.Compose(
                transforms.RGB(),
                transforms.RandomResizedCrop((32, 32), scale=(0.2, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(
                    brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8
                ),
                transforms.RandomGrayscale(p=0.2),
                transforms.PILGaussianBlur(p=0.5),  # records the 16th/17th entries
                transforms.ToImage(**spt.data.static.CIFAR10),
            )

        torch.manual_seed(0)
        original = transforms.Compose(
            transforms.RGB(), transforms.ToImage(**spt.data.static.CIFAR10)
        )
        transform = transforms.MultiViewTransform(
            [original, augmented_with_blur(), augmented_with_blur()]
        )
        samples = [
            transform({"image": _create_dummy_pil_image((32, 32)), "label": i})
            for i in range(4)
        ]
        batch = torch.utils.data.default_collate(samples)

        module = Mock()
        module.backbone = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 16))
        module.projector = nn.Linear(16, 8)
        module.simclr_loss = spt.losses.NTXEntLoss(temperature=0.5)
        module.equi = EquivarianceModule(
            16,
            projector_dims=(16, 8),
            param_dim=17,
            param_projector_dims=(8,),
            weight=0.5,
            param_keys={"blur": "PILGaussianBlur"},
        )
        module.equi_loss = spt.losses.NTXEntLoss(temperature=0.2)
        module.training = True
        module.log = Mock()

        result = forward_module.equimod(module, batch, "fit")

        logged = {call.args[0]: call.args[1] for call in module.log.call_args_list}
        assert torch.allclose(
            result["loss"], logged["fit/inv"] + 0.5 * logged["fit/equi"], atol=1e-6
        )

    @pytest.mark.parametrize("container", ["named", "nested_named"])
    def test_named_views_match_the_list_form(self, container):
        model = _equimod_module()
        model.train()
        model.log = Mock()
        batch = _equimod_batch(n=4)
        original, v1, v2 = batch["views"]
        named = {"original": original, "view_a": v1, "view_b": v2}
        # Module.training_step adds batch_idx beside the views
        if container == "named":
            other = {**named, "batch_idx": 0}
        else:
            other = {"views": named, "batch_idx": 0}

        from_list = model({**batch, "batch_idx": 0}, "fit")
        from_named = model(other, "fit")

        assert torch.allclose(from_named["loss"], from_list["loss"], atol=1e-6)
        assert torch.equal(from_named["label"], from_list["label"])

    def test_eval_mode_skips_loss(self):
        model = _equimod_module()
        model.eval()
        batch = _equimod_batch(n=4)
        result = forward_module.equimod(model, batch, "fit")
        assert "loss" not in result
        assert result["embedding"].shape == (8, 16)

    def test_validation_single_view(self):
        model = _equimod_module()
        model.eval()
        batch = {"image": torch.randn(4, 3, 32, 32), "label": torch.arange(4)}
        result = forward_module.equimod(model, batch, "validate")
        assert result["embedding"].shape == (4, 16)
        assert torch.equal(result["label"], torch.arange(4))
        assert "loss" not in result

    def test_two_views_is_rejected(self):
        model = _equimod_module()
        model.train()
        batch = _equimod_batch(n=4)
        with pytest.raises(ValueError, match="exactly 3 views"):
            forward_module.equimod(model, {"views": batch["views"][1:]}, "fit")
