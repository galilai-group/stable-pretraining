import pytest
import torch
import torch.nn.functional as F

from stable_pretraining.losses import SCELoss

pytestmark = pytest.mark.unit


@pytest.fixture
def representations():
    torch.manual_seed(42)

    queries = torch.randn(8, 128, requires_grad=True)
    keys = torch.randn(8, 128)
    queue = torch.randn(100, 128)

    return queries, keys, queue


# make sure loss returns finite scalar
def test_sce_loss_is_finite(representations):
    queries, keys, queue = representations

    loss = SCELoss()(queries, keys, queue)

    assert loss.ndim == 0
    assert torch.isfinite(loss)


# make sure gradients go back
def test_sce_backward(representations):
    queries, keys, queue = representations

    loss = SCELoss()(queries, keys, queue)
    loss.backward()

    assert queries.grad is not None
    assert torch.isfinite(queries.grad).all()
    assert queries.grad.abs().sum() > 0


# SCE reduces to InfoNCE when lambda_weight = 1.
def test_sce_lambda_one_matches_infonce(representations):
    queries, keys, queue = representations

    sce_loss = SCELoss(temperature=0.2, lambda_weight=1.0)(queries, keys, queue)

    q = F.normalize(queries, dim=-1)
    k = F.normalize(keys, dim=-1)
    memory = F.normalize(queue, dim=-1)

    positives = (q * k).sum(dim=-1, keepdim=True)
    negatives = q @ memory.T

    logits = torch.cat([positives, negatives], dim=1) / 0.2

    labels = torch.zeros(
        queries.shape[0],
        dtype=torch.long,
        device=queries.device,
    )

    reference_loss = F.cross_entropy(logits, labels)

    torch.testing.assert_close(sce_loss, reference_loss)


# invalid hyperparameters
@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": 0},
        {"temperature": -0.1},
        {"target_temperature": 0},
        {"target_temperature": -0.1},
        {"lambda_weight": -0.1},
        {"lambda_weight": 1.1},
    ],
)
def test_sce_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        SCELoss(**kwargs)


# verify changing lambda changes loss
def test_sce_lambda_changes_loss(representations):
    queries, keys, queue = representations

    hard_loss = SCELoss(lambda_weight=1.0)(queries, keys, queue)

    soft_loss = SCELoss(lambda_weight=0.0)(queries, keys, queue)

    assert not torch.allclose(hard_loss, soft_loss)


def test_sce_teacher_gradients_detached():
    queries = torch.randn(4, 16, requires_grad=True)
    keys = torch.randn(4, 16, requires_grad=True)
    queue = torch.randn(10, 16, requires_grad=True)

    loss = SCELoss()(
        queries,
        keys.detach(),
        queue.detach(),
    )

    loss.backward()

    assert queries.grad is not None
    assert keys.grad is None
    assert queue.grad is None


def test_sce_soft_targets_sum_to_one(representations):
    _, keys, queue = representations

    keys = F.normalize(keys, dim=-1)
    queue = F.normalize(queue, dim=-1)

    negative_probs = F.softmax(
        (keys @ queue.T) / 0.05,
        dim=1,
    )

    relational_probs = torch.cat(
        [torch.zeros(keys.shape[0], 1), negative_probs],
        dim=1,
    )

    hard_targets = torch.zeros_like(relational_probs)
    hard_targets[:, 0] = 1.0

    lam = 0.5
    targets = lam * hard_targets + (1 - lam) * relational_probs

    torch.testing.assert_close(
        targets.sum(dim=1),
        torch.ones(keys.shape[0]),
    )

    torch.testing.assert_close(
        targets[:, 0],
        torch.full((keys.shape[0],), lam),
    )


def test_sce_matches_manual_calculation():
    queries = torch.tensor([[1.0, 0.0]])
    keys = torch.tensor([[1.0, 0.0]])
    queue = torch.tensor(
        [
            [0.0, 1.0],
            [-1.0, 0.0],
        ]
    )

    temperature = 0.2
    target_temperature = 0.5
    lambda_weight = 0.5

    loss_fn = SCELoss(
        temperature=temperature,
        target_temperature=target_temperature,
        lambda_weight=lambda_weight,
    )

    actual_loss = loss_fn(queries, keys, queue)

    # Student: positive similarity followed by queue similarities
    student_logits = torch.tensor([[1.0, 0.0, -1.0]]) / temperature

    # Teacher: queue similarities only; the positive gets zero relational probability
    teacher_logits = torch.tensor([[0.0, -1.0]]) / target_temperature
    negative_probs = F.softmax(teacher_logits, dim=1)

    relational_probs = torch.cat(
        [torch.zeros(1, 1), negative_probs],
        dim=1,
    )

    hard_targets = torch.tensor([[1.0, 0.0, 0.0]])

    targets = lambda_weight * hard_targets + (1.0 - lambda_weight) * relational_probs

    expected_loss = -(targets * F.log_softmax(student_logits, dim=1)).sum(dim=1).mean()

    assert torch.allclose(actual_loss, expected_loss, atol=1e-6)


@pytest.mark.parametrize("scale", [0.0, 1e-8, 1.0, 1e4, 1e8])
@pytest.mark.parametrize("temperature", [0.2, 1e-4])
def test_sce_extreme_inputs_are_finite(scale, temperature):
    """SCE loss and student gradients remain finite for extreme inputs."""
    torch.manual_seed(42)

    queries = (torch.randn(4, 16) * scale).requires_grad_()

    keys = torch.randn(4, 16) * scale
    queue = torch.randn(8, 16) * scale

    loss_fn = SCELoss(
        temperature=temperature,
        target_temperature=1e-4,
    )

    loss = loss_fn(queries, keys, queue)

    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()

    assert queries.grad is not None
    assert torch.isfinite(queries.grad).all()


def _tiny_sce(**kwargs):
    from stable_pretraining.methods.sce import SCE

    torch.manual_seed(0)
    backbone = torch.nn.Sequential(
        torch.nn.Conv2d(3, 8, 3, padding=1),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(8, 16),
    )
    return SCE(encoder_name=backbone, projector_dims=(32, 8), **kwargs)


def _reference_sce_loss(q, k, queue, tau, tau_m, lam):
    """Float64 per-sample implementation of Eqs. 3, 6, 7, 8 (queue as memory)."""
    q, k, queue = (F.normalize(t.double(), dim=-1) for t in (q, k, queue))
    total = 0.0
    for i in range(q.shape[0]):
        bank = torch.cat([k[i : i + 1], queue])  # column 0 is the positive
        log_p = torch.log_softmax(bank @ q[i] / tau, dim=0)
        s = torch.softmax(queue @ k[i] / tau_m, dim=0)  # 1[i != k] masks column 0
        w = torch.cat([torch.tensor([lam], dtype=torch.float64), (1 - lam) * s])
        total = total - (w * log_p).sum()
    return total / q.shape[0]


def test_sce_class_matches_reference_and_forward_function():
    """The class two-view path, the forward function and Eqs. 3-8 agree."""
    model = _tiny_sce(queue_length=16, temperature=0.2, target_temperature=0.05)
    other = _tiny_sce(queue_length=16, temperature=0.2, target_temperature=0.05)
    model.train()
    other.train()
    g = torch.Generator().manual_seed(1)
    for step in range(3):
        v1 = torch.randn(4, 3, 8, 8, generator=g)
        v2 = torch.randn(4, 3, 8, 8, generator=g)
        queue_before = model.queue.get().clone()
        out = model(v1, v2)
        fn_out = other({"view1": v1, "view2": v2}, stage="fit")
        torch.testing.assert_close(out.loss, fn_out["loss"])
        torch.testing.assert_close(model.queue.get(), other.queue.get())
        assert model.queue.get().shape == (4 * (step + 1), 8)
        with torch.no_grad():
            k = model.projector.forward_teacher(model.backbone.forward_teacher(v2))
        ref = _reference_sce_loss(out.queries, k, queue_before, 0.2, 0.05, 0.5)
        torch.testing.assert_close(out.loss.double(), ref, rtol=1e-5, atol=1e-6)
        if step > 0:
            assert out.loss > 0


def test_sce_class_eval_does_not_update_queue():
    model = _tiny_sce(queue_length=16)
    v1, v2 = torch.randn(2, 3, 8, 8), torch.randn(2, 3, 8, 8)
    model.train()
    model(v1, v2)
    model.eval()
    out = model(v1, v2)
    # Eval-mode tensor calls run stage "validate": embedding only.
    assert out.loss is None and "queries" not in out
    assert model.queue.get().shape == (2, 8)
    single = model(v1)
    assert single.loss is None and "queries" not in single
    assert single.embedding.shape == (2, 16)


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.8])
def test_sce_matches_float64_reference(lam):
    """Loss and query gradients match an independent float64 reference.

    Queries and keys differ, so computing the teacher relations from the
    queries instead of the keys is caught.
    """
    torch.manual_seed(0)
    queries = torch.randn(6, 12, dtype=torch.float64, requires_grad=True)
    keys = torch.randn(6, 12, dtype=torch.float64)
    queue = torch.randn(20, 12, dtype=torch.float64)

    loss = SCELoss(temperature=0.1, target_temperature=0.07, lambda_weight=lam)(
        queries, keys, queue
    )
    (grad,) = torch.autograd.grad(loss, queries)

    ref_queries = queries.detach().clone().requires_grad_()
    ref = _reference_sce_loss(ref_queries, keys, queue, 0.1, 0.07, lam)
    (ref_grad,) = torch.autograd.grad(ref, ref_queries)

    torch.testing.assert_close(loss, ref)
    torch.testing.assert_close(grad, ref_grad)


def test_sce_class_accepts_positional_stage():
    """``model(batch, "fit")`` (as OnlineProbe calls it) equals the keyword form."""
    model = _tiny_sce(queue_length=16)
    other = _tiny_sce(queue_length=16)
    model.train()
    other.train()
    g = torch.Generator().manual_seed(2)
    for _ in range(2):
        batch = {
            "view1": torch.randn(4, 3, 8, 8, generator=g),
            "view2": torch.randn(4, 3, 8, 8, generator=g),
        }
        out_pos = model(batch, "fit")
        out_kw = other(batch, stage="fit")
        torch.testing.assert_close(out_pos["loss"], out_kw["loss"])
    assert out_pos["loss"] > 0
    with pytest.raises(ValueError, match="stage"):
        model(batch)
