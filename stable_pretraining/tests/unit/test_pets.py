import lightning as pl
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from stable_pretraining.losses import GaussianNLLLoss
from stable_pretraining.methods.pets import PETS, ProbabilisticEnsembleMember
from stable_pretraining.tests.utils import BoringTrainer


# --------------------------------------------------------------------------- #
# Loss tests
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_gaussian_nll_reference_value():
    # mean=0, target=1, log_var=0 -> per-element NLL = 0.5 * (1 * 1 + 0) = 0.5
    # penalty = 0.01 * D * (0.5 - (-10)) = 0.105 * D
    D = 3
    loss_fn = GaussianNLLLoss(bound_coef=0.01)
    loss = loss_fn(
        mean=torch.zeros(8, D),
        log_var=torch.zeros(8, D),
        target=torch.ones(8, D),
        max_log_var=torch.full((D,), 0.5),
        min_log_var=torch.full((D,), -10.0),
    )
    assert torch.isclose(loss, torch.tensor(0.5 + 0.105 * D), atol=1e-5)


@pytest.mark.unit
def test_gaussian_nll_finite_on_extreme_log_var():
    D = 3
    mean = torch.zeros(8, D, requires_grad=True)
    log_var = torch.full((8, D), -50.0, requires_grad=True)
    max_lv = torch.full((D,), 0.5, requires_grad=True)
    min_lv = torch.full((D,), -10.0, requires_grad=True)

    loss = GaussianNLLLoss()(mean, log_var, torch.full((8, D), 1e3), max_lv, min_lv)
    loss.backward()

    assert torch.isfinite(loss)
    for t in (mean, log_var, max_lv, min_lv):
        assert torch.isfinite(t.grad).all()


@pytest.mark.unit
def test_member_loss_and_grads_finite_on_extreme_inputs():
    member = ProbabilisticEnsembleMember(state_dim=4, action_dim=2)
    x = torch.randn(16, 6) * 1e4
    target = torch.randn(16, 4) * 1e4

    mean, log_var = member(x)
    loss = GaussianNLLLoss()(
        mean, log_var, target, member.max_log_var, member.min_log_var
    )
    loss.backward()

    assert torch.isfinite(loss)
    for name, p in member.named_parameters():
        assert torch.isfinite(p.grad).all(), name


# --------------------------------------------------------------------------- #
# Helpers for the Manager tests
# --------------------------------------------------------------------------- #


class _TransitionDataset(Dataset):
    """Random (s, a, s') transitions as dicts."""

    def __init__(self, n=64, state_dim=4, action_dim=1):
        self.state = torch.randn(n, state_dim)
        self.action = torch.randn(n, action_dim)
        self.next_state = self.state + 0.1 * torch.randn(n, state_dim)

    def __len__(self):
        return len(self.state)

    def __getitem__(self, i):
        return {
            "state": self.state[i],
            "action": self.action[i],
            "next_state": self.next_state[i],
        }


class _TransitionData(pl.LightningDataModule):
    def train_dataloader(self):
        return DataLoader(
            _TransitionDataset(), batch_size=16, shuffle=True, drop_last=True
        )


def _make_pets():
    return PETS(
        state_dim=4,
        action_dim=1,
        num_models=2,
        hidden_dim=16,
        optim={"optimizer": {"type": "AdamW", "lr": 1e-3}},
    )


def _make_trainer(max_steps, root):
    return BoringTrainer(
        max_steps=max_steps,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        num_sanity_val_steps=0,
        default_root_dir=str(root),
    )


# --------------------------------------------------------------------------- #
# Manager tests
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_pets_trains_through_manager(tmp_path):
    module = _make_pets()
    before = [p.detach().clone() for p in module.parameters()]

    trainer = _make_trainer(3, tmp_path)
    spt.Manager(trainer=trainer, module=module, data=_TransitionData(), seed=0)()

    losses = [v for k, v in trainer.callback_metrics.items() if "loss" in k]
    assert losses and all(torch.isfinite(v) for v in losses)
    assert trainer.global_step == 3
    assert any(
        not torch.equal(b, a.detach()) for b, a in zip(before, module.parameters())
    )


@pytest.mark.unit
def test_pets_dynamics_gradients_nonzero():
    module = _make_pets()
    module.train()
    batch = next(iter(DataLoader(_TransitionDataset(), batch_size=16)))
    out = module(batch, "train")
    out["loss"].backward()

    assert torch.isfinite(out["loss"])
    for member in module.models:
        grads = [p.grad for p in member.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)


@pytest.mark.unit
def test_pets_resumes_from_checkpoint(tmp_path):
    module = _make_pets()
    trainer = _make_trainer(3, tmp_path)
    spt.Manager(trainer=trainer, module=module, data=_TransitionData(), seed=0)()
    ckpt = tmp_path / "pets.ckpt"
    trainer.save_checkpoint(str(ckpt))
    saved = {k: v.detach().clone() for k, v in module.state_dict().items()}

    # Resume at the checkpoint's own step: no training is left, so the weights
    # can only match the saved ones if they were actually restored.
    fresh = _make_pets()
    trainer2 = _make_trainer(3, tmp_path)
    spt.Manager(
        trainer=trainer2,
        module=fresh,
        data=_TransitionData(),
        seed=0,
        ckpt_path=str(ckpt),
        weights_only=False,  # restore step counter + optimizer, not just weights
    )()

    assert trainer2.global_step == 3
    for k, v in fresh.state_dict().items():
        assert torch.equal(v, saved[k]), k
