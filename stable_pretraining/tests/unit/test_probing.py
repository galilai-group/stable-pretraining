"""Unit tests for probing functionality (linear probe and KNN)."""

from unittest.mock import Mock, patch

import lightning.pytorch as pl
import pytest
import torch
import torch.nn as nn
import torchmetrics


@pytest.mark.unit
class TestProbingUnit:
    """Unit tests for probing components without actual model training."""

    def test_online_probe_initialization(self):
        """Test OnlineProbe callback initialization."""
        with patch("stable_pretraining.callbacks.OnlineProbe") as mock_probe:
            mock_module = Mock()
            mock_linear = Mock(spec=nn.Linear)
            mock_loss_fn = Mock(spec=nn.CrossEntropyLoss)
            mock_metrics = Mock(spec=torchmetrics.classification.MulticlassAccuracy)

            mock_probe(
                mock_module,
                name="linear_probe",
                input="embedding",
                target="label",
                probe=mock_linear,
                loss_fn=mock_loss_fn,
                metrics=mock_metrics,
            )

            mock_probe.assert_called_once_with(
                mock_module,
                name="linear_probe",
                input="embedding",
                target="label",
                probe=mock_linear,
                loss_fn=mock_loss_fn,
                metrics=mock_metrics,
            )

    def test_online_knn_initialization(self):
        """Test OnlineKNN callback initialization."""
        with patch("stable_pretraining.callbacks.OnlineKNN") as mock_knn:
            mock_module = Mock()
            mock_metrics = Mock(spec=torchmetrics.classification.MulticlassAccuracy)

            mock_knn(
                mock_module,
                name="knn_probe",
                input="embedding",
                target="label",
                queue_length=50000,
                metrics=mock_metrics,
                k=10,
                input_dim=512,
            )

            mock_knn.assert_called_once_with(
                mock_module,
                name="knn_probe",
                input="embedding",
                target="label",
                queue_length=50000,
                metrics=mock_metrics,
                k=10,
                input_dim=512,
            )

    def test_forward_function_with_eval_mode(self):
        """Test forward function for feature extraction in eval mode."""
        mock_backbone = Mock()
        mock_logits = torch.randn(2, 512)
        mock_backbone.return_value = {"logits": mock_logits}

        mock_module = Mock()
        mock_module.backbone = mock_backbone

        def forward(self, batch, stage):
            with torch.inference_mode():
                x = batch["image"]
                batch["embedding"] = self.backbone(x)["logits"]
            return batch

        # Test forward pass
        batch = {"image": torch.randn(2, 3, 224, 224)}
        forward_bound = forward.__get__(mock_module, type(mock_module))
        result = forward_bound(batch, "val")

        # Verify
        mock_backbone.assert_called_once_with(batch["image"])
        assert "embedding" in result
        assert torch.allclose(result["embedding"], mock_logits)

    def test_backbone_modification(self):
        """Test backbone modification for feature extraction."""
        with patch("transformers.AutoModelForImageClassification") as mock_auto_model:
            # Mock the model structure
            mock_model = Mock()
            mock_classifier = Mock()
            mock_classifier.__getitem__ = Mock(
                side_effect=lambda i: Mock() if i == 0 else Mock()
            )
            mock_classifier.__setitem__ = Mock()
            mock_model.classifier = mock_classifier
            mock_auto_model.from_pretrained.return_value = mock_model

            # Load and modify model
            backbone = mock_auto_model.from_pretrained("microsoft/resnet-18")
            backbone.classifier[1] = nn.Identity()

            # Verify modification
            mock_classifier.__setitem__.assert_called_once()
            call_args = mock_classifier.__setitem__.call_args
            assert call_args[0][0] == 1  # Index 1
            assert isinstance(call_args[0][1], nn.Identity)

    def test_eval_only_wrapper(self):
        """Test EvalOnly wrapper for backbone."""
        with patch("stable_pretraining.backbone.EvalOnly") as mock_eval_only:
            mock_backbone = Mock()

            eval_backbone = mock_eval_only(mock_backbone)

            mock_eval_only.assert_called_once_with(mock_backbone)
            assert eval_backbone is not None

    def test_transform_composition(self):
        """Test transform composition for train and validation."""
        with patch("stable_pretraining.data.transforms") as mock_transforms:
            mean = [0.485, 0.456, 0.406]
            std = [0.229, 0.224, 0.225]

            # Mock transform components
            mock_transforms.Compose.return_value = Mock()

            # Train transform
            mock_transforms.Compose(
                mock_transforms.RGB(),
                mock_transforms.RandomResizedCrop((224, 224)),
                mock_transforms.ToImage(mean=mean, std=std),
            )

            # Val transform
            mock_transforms.Compose(
                mock_transforms.RGB(),
                mock_transforms.Resize((256, 256)),
                mock_transforms.CenterCrop((224, 224)),
                mock_transforms.ToImage(mean=mean, std=std),
            )

            assert mock_transforms.Compose.call_count == 2

    def test_linear_probe_components(self):
        """Test linear probe components."""
        # Test linear layer
        linear = nn.Linear(512, 10)
        assert linear.in_features == 512
        assert linear.out_features == 10

        # Test loss function
        loss_fn = nn.CrossEntropyLoss()
        preds = torch.randn(4, 10)
        labels = torch.tensor([0, 1, 2, 3])
        loss = loss_fn(preds, labels)
        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0

        # Test metrics
        metric = torchmetrics.classification.MulticlassAccuracy(10)
        metric.update(preds, labels)
        acc = metric.compute()
        assert isinstance(acc, torch.Tensor)

    def test_knn_parameters(self):
        """Test KNN probe parameters."""
        # Test parameters
        queue_size = 50000
        k = 10
        features_dim = 512

        # Verify reasonable values
        assert queue_size > 0
        assert k > 0
        assert k < queue_size
        assert features_dim > 0

    def test_trainer_configuration_for_probing(self):
        """Test trainer configuration for probing."""
        with patch("lightning.Trainer") as mock_trainer:
            mock_callbacks = [Mock(), Mock()]

            mock_trainer(
                max_steps=10,
                num_sanity_val_steps=1,
                callbacks=mock_callbacks,
                precision="16",
                logger=False,
                enable_checkpointing=False,
            )

            call_kwargs = mock_trainer.call_args[1]
            assert call_kwargs["max_steps"] == 10
            assert call_kwargs["precision"] == "16"
            assert len(call_kwargs["callbacks"]) == 2

    def test_module_without_optimizer(self):
        """Test module creation without optimizer for frozen backbone."""
        with patch("stable_pretraining.Module") as mock_module:
            mock_backbone = Mock()
            mock_forward = Mock()

            mock_module(backbone=mock_backbone, forward=mock_forward, optim=None)

            mock_module.assert_called_once_with(
                backbone=mock_backbone, forward=mock_forward, optim=None
            )

    def test_online_probe_lifecycle_methods(self):
        """Test OnlineProbe callback lifecycle methods."""
        from stable_pretraining.callbacks import OnlineProbe
        from stable_pretraining import Module

        # Create probe with mock components
        module = Module(optim=None)
        probe = OnlineProbe(
            module=module,
            name="test_probe",
            input="embedding",
            target="label",
            probe=nn.Linear(128, 10),
            loss=nn.CrossEntropyLoss(),
            metrics={"accuracy": torchmetrics.classification.MulticlassAccuracy(10)},
        )
        module.configure_model()

        # Test that lifecycle methods exist
        assert hasattr(probe, "setup")
        assert hasattr(probe, "on_train_batch_end")
        assert hasattr(probe, "on_validation_batch_end")
        assert hasattr(probe, "on_validation_epoch_end")
        assert hasattr(probe, "state_dict")
        assert hasattr(probe, "load_state_dict")

        # Test that probe_module property exists but is not accessible before setup
        # Note: hasattr returns False for properties that raise AttributeError
        # So we check if it's a property on the class instead
        assert len(module.callbacks_metrics) == 1
        assert len(module.callbacks_modules) == 1
        module.configure_optimizers()

    @pytest.mark.parametrize("with_metrics", [True, False])
    def test_online_probe_validate_after_fit(self, tmp_path, with_metrics):
        """Lightning calls ``configure_model`` again on ``validate``."""
        from stable_pretraining import Module
        from stable_pretraining.callbacks import OnlineProbe

        def forward(self, batch, stage):
            embedding = self.backbone(batch["x"])
            return {"embedding": embedding, "loss": embedding.square().mean()}

        def add_probe():
            metric = torchmetrics.classification.MulticlassAccuracy(2)
            return OnlineProbe(
                module,
                name="probe",
                input="embedding",
                target="label",
                probe=lambda _: nn.Linear(4, 2),
                loss=nn.CrossEntropyLoss(),
                metrics=metric if with_metrics else None,
            )

        module = Module(backbone=nn.Linear(4, 4), forward=forward)
        probe = add_probe()
        trainer = pl.Trainer(
            max_epochs=1,
            accelerator="cpu",
            callbacks=[probe],
            logger=False,
            enable_checkpointing=False,
            default_root_dir=tmp_path,
        )
        loader = torch.utils.data.DataLoader([{"x": torch.ones(4), "label": 0}] * 4)
        trainer.fit(module, loader)
        trained = probe.module
        trainer.validate(module, loader)
        assert probe.module is trained

        add_probe()  # a second probe with the same name is still refused
        with pytest.raises(AssertionError):
            module.configure_model()

    def test_online_knn_multilabel_requires_num_classes(self):
        """Test that multi-label mode needs an explicit class count."""
        from stable_pretraining.callbacks import OnlineKNN

        with pytest.raises(ValueError, match="You must provide `num_classes`"):
            OnlineKNN(
                name="knn_probe",
                input="embedding",
                target="label",
                queue_length=100,
                metrics={},
                multi_label=True,
            )

    def test_online_knn_multilabel_math(self):
        """Test the multi-label KNN distance weighting and voting math."""
        from stable_pretraining.callbacks import OnlineKNN

        knn = OnlineKNN(
            name="knn_probe",
            input="embedding",
            target="label",
            queue_length=10,
            metrics={},
            k=2,
            temperature=1.0,  # dist_weight = 1 / (dist + 1)
            multi_label=True,
            num_classes=3,
        )

        # Setup mock data
        query = torch.tensor([[0.0, 0.0]])
        cached_features = torch.tensor(
            [
                [0.0, 0.0],  # dist=0 -> weight=1.0
                [2.0, 0.0],  # dist=2 -> weight=0.3333
                [10.0, 10.0],  # Ignored because k=2
            ]
        )

        cached_labels = torch.tensor(
            [[1.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        )

        preds = knn._compute_knn_predictions(query, cached_features, cached_labels)

        # Expected votes:
        # Class 0: (1.0 * 1) + (0.333 * 1) = 1.333 / 1.333 = 1.0
        # Class 1: (1.0 * 0) + (0.333 * 1) = 0.333 / 1.333 = 0.25
        # Class 2: (1.0 * 1) + (0.333 * 0) = 1.000 / 1.333 = 0.75
        expected = torch.tensor([[1.00, 0.25, 0.75]])

        assert torch.allclose(preds, expected, atol=1e-3)
