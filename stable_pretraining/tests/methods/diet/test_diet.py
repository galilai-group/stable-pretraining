"""Contract tests for DIET's sample-index classification objective."""

import pytest
import lightning as pl
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import MulticlassAccuracy

import stable_pretraining as spt
from stable_pretraining.data import FromTorchDataset
from stable_pretraining.methods import DIET

pytestmark = pytest.mark.unit


def _encoder():
    return nn.Sequential(nn.Conv2d(3, 8, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())


def _model(num_samples=5, label_smoothing=0.8):
    return DIET(
        encoder_name=_encoder(),
        num_samples=num_samples,
        label_smoothing=label_smoothing,
    )


def test_training_uses_stable_sample_indices_and_backpropagates():
    model = _model()
    model.train()
    images = torch.randn(3, 3, 4, 4)
    sample_idx = torch.tensor([4, 1, 3])
    labels = torch.tensor([0, 0, 2])

    output = model(
        {"image": images, "sample_idx": sample_idx, "label": labels}, stage="fit"
    )

    assert output["logits"].shape == (3, 5)
    assert output["embedding"].shape == (3, 8)
    assert torch.equal(output["label"], labels)
    assert model.index_classifier.bias is None
    assert torch.isfinite(output["loss"])
    output["loss"].backward()
    assert model.index_classifier.weight.grad.abs().sum() > 0
    assert model.backbone[0].weight.grad.abs().sum() > 0


def test_loss_matches_label_smoothed_cross_entropy_reference():
    model = _model(label_smoothing=0.8).train()
    batch = {
        "image": torch.randn(3, 3, 4, 4),
        "sample_idx": torch.tensor([4, 1, 3]),
    }

    output = model(batch, stage="fit")
    expected = F.cross_entropy(
        output["logits"], batch["sample_idx"], label_smoothing=0.8
    )
    unsmoothed = F.cross_entropy(output["logits"], batch["sample_idx"])

    torch.testing.assert_close(output["loss"], expected)
    assert not torch.isclose(output["loss"], unsmoothed)


def test_index_targets_not_semantic_labels_define_the_loss():
    model = _model()
    model.train()
    images = torch.randn(2, 3, 4, 4)
    sample_idx = torch.tensor([2, 0])
    first = model(
        {"image": images, "sample_idx": sample_idx, "label": torch.tensor([0, 0])},
        stage="fit",
    )
    second = model(
        {"image": images, "sample_idx": sample_idx, "label": torch.tensor([1, 1])},
        stage="fit",
    )
    torch.testing.assert_close(first["loss"], second["loss"])


def test_reordering_batch_keeps_per_example_index_loss():
    model = _model()
    model.train()
    images = torch.randn(3, 3, 4, 4)
    sample_idx = torch.tensor([3, 1, 4])
    loss = model({"image": images, "sample_idx": sample_idx}, stage="fit")["loss"]
    permutation = torch.tensor([2, 0, 1])
    reordered_loss = model(
        {
            "image": images[permutation],
            "sample_idx": sample_idx[permutation],
        },
        stage="fit",
    )["loss"]
    torch.testing.assert_close(loss, reordered_loss)


def test_from_torch_dataset_keeps_sample_indices_when_loader_shuffles():
    source = TensorDataset(torch.arange(5), torch.zeros(5, dtype=torch.long))
    dataset = FromTorchDataset(source, names=["image", "label"])
    batch = next(iter(DataLoader(dataset, batch_size=5, sampler=[3, 1, 4, 0, 2])))
    assert batch["sample_idx"].tolist() == [3, 1, 4, 0, 2]


def test_evaluation_returns_embedding_without_index_classifier_loss():
    model = _model().eval()
    images = torch.randn(2, 3, 4, 4)

    with torch.no_grad():
        output = model({"image": images}, stage="test")

    assert output["embedding"].shape == (2, 8)
    assert output["logits"] is None
    assert output["loss"].item() == 0
    assert not output["embedding"].requires_grad


def test_validation_dict_preserves_semantic_labels_without_training_loss():
    model = _model()
    model.train()
    labels = torch.tensor([2, 4])
    output = model(
        {
            "image": torch.randn(2, 3, 4, 4),
            "sample_idx": torch.tensor([0, 1]),
            "label": labels,
        },
        stage="validate",
    )
    assert torch.equal(output["label"], labels)
    assert output["loss"].item() == 0
    assert output["logits"] is None


def test_training_requires_valid_sample_indices():
    model = _model().train()
    images = torch.randn(2, 3, 4, 4)
    with pytest.raises(ValueError, match="requires stable sample_idx"):
        model({"image": images}, stage="fit")
    with pytest.raises(ValueError, match="sample_idx must have shape"):
        model({"image": images, "sample_idx": torch.tensor([[0, 1]])}, stage="fit")
    with pytest.raises(ValueError, match="sample_idx values must be"):
        model({"image": images, "sample_idx": torch.tensor([0, 5])}, stage="fit")


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"num_samples": 0}, "num_samples must be positive"),
        ({"label_smoothing": 1.0}, "label_smoothing must be"),
    ],
)
def test_constructor_rejects_invalid_objective_configuration(kwargs, message):
    with pytest.raises(ValueError, match=message):
        DIET(encoder_name=_encoder(), **kwargs)


def test_manager_trains_with_probe_and_resumes_checkpoint(tmp_path):
    generator = torch.Generator().manual_seed(7)
    images = torch.randn(2, 3, 4, 4, generator=generator)
    labels = torch.arange(2)
    dataset = FromTorchDataset(TensorDataset(images, labels), names=["image", "label"])

    class StopAfterOneStep(pl.Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            trainer.should_stop = True

    def run(ckpt_path=None, stop_after_one_step=False):
        model = _model(num_samples=2)
        model.optim = {"optimizer": {"type": "SGD", "lr": 0.01}}
        train_loader = DataLoader(dataset, batch_size=2, shuffle=False)
        val_loader = DataLoader(dataset, batch_size=2, shuffle=False)
        data = spt.data.DataModule(train=train_loader, val=val_loader)
        probe = spt.callbacks.OnlineProbe(
            model,
            name="diet_probe",
            input="embedding",
            target="label",
            probe=nn.Linear(model.embed_dim, 2),
            loss=nn.CrossEntropyLoss(),
            optimizer={"type": "SGD", "lr": 0.01},
            metrics={"accuracy": MulticlassAccuracy(2)},
            verbose=False,
        )
        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=4,
            max_steps=2,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            callbacks=[probe] + ([StopAfterOneStep()] if stop_after_one_step else []),
        )
        spt.Manager(
            trainer=trainer,
            module=model,
            data=data,
            seed=11,
            ckpt_path=ckpt_path,
            weights_only=False,
        )()
        return trainer

    first_trainer = run(stop_after_one_step=True)
    assert first_trainer.global_step == 1
    checkpoint = (tmp_path / "diet.ckpt").resolve()
    first_trainer.save_checkpoint(checkpoint)

    resumed_trainer = run(ckpt_path=checkpoint)
    assert resumed_trainer.global_step == 2


def test_tensor_call_returns_output_matching_batch_dict_path():
    model = _model().train()
    images = torch.randn(3, 3, 4, 4)
    sample_idx = torch.tensor([4, 1, 3])

    output = model(images, sample_idx)
    reference = model({"image": images, "sample_idx": sample_idx}, stage="fit")

    torch.testing.assert_close(output.loss, reference["loss"])
    torch.testing.assert_close(output.logits, reference["logits"])
    torch.testing.assert_close(output.embedding, reference["embedding"])


def test_tensor_call_without_indices_embeds_only():
    model = _model().eval()
    output = model(torch.randn(2, 3, 4, 4))
    assert output.embedding.shape == (2, 8)
    assert output.logits is None
    assert output.loss.item() == 0


def test_tensor_call_without_indices_only_embeds():
    # Without sample_idx DIET cannot train: the call embeds (as on main); a
    # training batch dict without indices is still an error.
    model = _model().train()
    out = model(torch.randn(2, 3, 4, 4))
    assert not out.loss and out.embedding.shape[0] == 2
    with pytest.raises(ValueError, match="sample_idx"):
        model({"image": torch.randn(2, 3, 4, 4)}, stage="fit")


def test_batch_dict_accepts_positional_stage_like_wrapping_callbacks():
    model = _model().train()
    batch = {"image": torch.randn(2, 3, 4, 4), "sample_idx": torch.tensor([0, 1])}
    torch.testing.assert_close(
        model(batch, "fit")["loss"], model(batch, stage="fit")["loss"]
    )


def test_batch_dict_requires_stage():
    with pytest.raises(ValueError, match="needs a stage"):
        _model()({"image": torch.randn(2, 3, 4, 4)})
