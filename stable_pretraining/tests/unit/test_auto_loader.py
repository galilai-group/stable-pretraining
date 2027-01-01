"""Loader arguments that the user left out are chosen; the others are respected."""

import os

import lightning as pl
import pytest
import torch
from loguru import logger
from torch.utils.data import DataLoader

import stable_pretraining as spt
from stable_pretraining.data import auto_loader
from stable_pretraining.data.auto_loader import tune_loader

pytestmark = pytest.mark.unit


class Numbers(torch.utils.data.Dataset):
    """The integers up to 32."""

    def __init__(self, extra=None):
        self.extra = extra

    def __len__(self):
        return 32

    def __getitem__(self, idx):
        return {"x": torch.tensor(idx)}


class FailsInWorker(Numbers):
    """Cannot be read by a data worker."""

    def __getitem__(self, idx):
        if torch.utils.data.get_worker_info() is not None:
            raise RuntimeError("only works in the training process")
        return super().__getitem__(idx)


class Stream(torch.utils.data.IterableDataset):
    """An iterable dataset."""

    def __iter__(self):
        return iter(range(8))


@pytest.fixture(autouse=True)
def eight_cpus(monkeypatch):
    monkeypatch.setattr(auto_loader, "_cpus_per_process", lambda devices: 8 // devices)
    monkeypatch.setattr(spt.get_config(), "_auto_speedup", True)
    if torch.multiprocessing.get_start_method() != "fork":
        pytest.skip("workers are chosen automatically only when they are forked")


def values(loader):
    return torch.cat([batch["x"] for batch in loader]).tolist()


def test_unset_workers_are_chosen_and_load_the_same_data():
    loader = tune_loader(DataLoader(Numbers(), batch_size=4))
    assert loader.num_workers == 6
    assert loader.persistent_workers
    assert values(loader) == values(loader) == list(range(32))


@pytest.mark.parametrize("workers", [0, 1])
def test_explicit_workers_are_kept(workers):
    loader = tune_loader(DataLoader(Numbers(), batch_size=4, num_workers=workers))
    assert loader.num_workers == workers
    assert tune_loader(DataLoader(Numbers(), 4, False, None, None, 0)).num_workers == 0


def test_devices_share_the_cpus():
    loader = DataLoader(Numbers(), batch_size=4)
    assert tune_loader(loader, num_devices=2).num_workers == 3


@pytest.mark.parametrize("passed", [{}, {"pin_memory": False}])
def test_pin_memory(monkeypatch, passed):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    loader = tune_loader(DataLoader(Numbers(), num_workers=0, **passed))
    assert loader.pin_memory is (not passed)


def test_off_switch():
    spt.set(auto_speedup=False)
    assert tune_loader(DataLoader(Numbers(), batch_size=4)).num_workers == 0


def test_iterable_dataset_is_left_alone():
    assert tune_loader(DataLoader(Stream())).num_workers == 0


@pytest.mark.parametrize("kind", ["file", "failing"])
def test_unsafe_dataset_stays_in_the_training_process(tmp_path, kind):
    messages = []
    sink = logger.add(messages.append, level="WARNING", format="{message}")
    with open(tmp_path / "data", "wb") as file:
        dataset = Numbers(extra=[file]) if kind == "file" else FailsInWorker()
        loader = tune_loader(DataLoader(dataset, batch_size=4))
    logger.remove(sink)
    assert loader.num_workers == 0
    assert values(loader) == list(range(32))
    assert len(messages) == 1 and "loading data in the training process" in messages[0]


def test_lambdas_and_local_classes_can_use_workers(tmp_path):
    class Local:
        pass

    dataset = Numbers(extra=[lambda x: x + 1, Local()])
    assert tune_loader(DataLoader(dataset, batch_size=4)).num_workers == 6
    with open(tmp_path / "data", "wb") as file:
        dataset = Numbers(extra=lambda: file.read())
        assert tune_loader(DataLoader(dataset, batch_size=4)).num_workers == 0


def test_tuning_does_not_change_the_random_state():
    torch.manual_seed(0)
    before = torch.get_rng_state()
    tune_loader(DataLoader(Numbers(), batch_size=4))
    assert torch.equal(before, torch.get_rng_state())


def test_workers_see_the_current_step():
    class Trainer:
        global_step = 0
        current_epoch = 0

    dataset = StepDataset()
    dataset.set_pl_trainer(Trainer())
    loader = tune_loader(DataLoader(dataset, batch_size=4))
    assert loader.num_workers > 0
    assert {int(s) for b in loader for s in b["global_step"]} == {0}
    dataset._trainer.global_step, dataset._trainer.current_epoch = 7, 2
    dataset.share_progress()
    batches = list(loader)
    assert {int(s) for b in batches for s in b["global_step"]} == {7}
    assert {int(s) for b in batches for s in b["current_epoch"]} == {2}


class StepDataset(spt.data.Dataset):
    """Samples that carry the training step."""

    def __len__(self):
        return 32

    def __getitem__(self, idx):
        return self.process_sample({"x": idx})


@pytest.mark.parametrize(
    "loader, expected",
    [
        (lambda: DataLoader(Numbers(), batch_size=4), "6 workers (automatic"),
        (lambda: DataLoader(Numbers(), num_workers=0), "0 workers (your choice)"),
        (lambda: DataLoader(Stream()), "IterableDataset"),
        (lambda: DataLoader(Numbers(), batch_size=32), "8 CPUs and 1 batches"),
    ],
)
def test_the_choice_is_explained(loader, expected):
    messages = []
    sink = logger.add(messages.append, level="INFO", format="{message}")
    tune_loader(loader())
    logger.remove(sink)
    assert any(expected in message for message in messages)


def test_one_loader_for_training_and_validation():
    """Validation in the middle of an epoch must not restart the training data."""
    loader = DataLoader(Numbers(), batch_size=4)
    data = spt.data.DataModule(train=loader, val=loader)
    train, val = data.train_dataloader(), data.val_dataloader()
    assert loader.num_workers == 0
    assert train.num_workers > 0 and val.num_workers > 0
    batches = iter(train)
    seen = next(batches)["x"].tolist()
    assert values(val) == list(range(32))
    seen += [i for batch in batches for i in batch["x"].tolist()]
    assert seen == list(range(32))


def test_the_given_loader_is_never_modified():
    loader = DataLoader(Numbers(), batch_size=4)
    before = dict(loader.__dict__)
    assert tune_loader(loader) is not loader
    assert loader.__dict__ == before
    loader = DataLoader(Numbers(), num_workers=0, pin_memory=False)
    assert tune_loader(loader) is loader


@pytest.fixture
def cpus():
    """The CPUs of this process, given back after the test."""
    if not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 4:
        pytest.skip("needs Linux and 4 CPUs")
    before = os.sched_getaffinity(0)
    yield before
    os.sched_setaffinity(0, before)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


def _join_a_group():
    store = torch.distributed.HashStore()
    torch.distributed.init_process_group("gloo", store=store, rank=0, world_size=1)


class _Cpus(torch.utils.data.Dataset):
    """Each sample is the number of CPUs that loaded it."""

    def __len__(self):
        return 64

    def __getitem__(self, i):
        return {"cpus": len(os.sched_getaffinity(0))}


@pytest.mark.parametrize("explicit", [False, True])
def test_workers_get_back_the_cpus_that_nccl_took(cpus, explicit):
    _join_a_group()
    auto_loader.remember_cpus()
    os.sched_setaffinity(0, {min(cpus)})  # what NCCL does
    options = {"num_workers": 2} if explicit else {}
    data = spt.data.DataModule(train=DataLoader(_Cpus(), batch_size=4, **options))
    seen = {int(n) for batch in data.train_dataloader() for n in batch["cpus"]}
    assert seen == {len(cpus)}


@pytest.mark.parametrize("case", ["one process", "off", "chosen before the Trainer"])
def test_cpus_that_the_user_chose_are_kept(cpus, monkeypatch, case):
    if case != "one process":
        _join_a_group()
    if case == "off":
        monkeypatch.setattr(spt.get_config(), "_auto_speedup", False)
    chosen = {min(cpus)}
    if case == "chosen before the Trainer":
        os.sched_setaffinity(0, chosen)
    auto_loader.remember_cpus()
    os.sched_setaffinity(0, chosen)
    auto_loader.restore_cpus()
    assert os.sched_getaffinity(0) == chosen


def test_the_trainer_remembers_the_cpus(monkeypatch):
    if not hasattr(os, "sched_getaffinity"):
        pytest.skip("needs Linux")
    monkeypatch.setattr(auto_loader, "_cpus_at_start", None)
    spt.Module  # loads the Trainer hook
    pl.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    assert auto_loader._cpus_at_start == os.sched_getaffinity(0)
