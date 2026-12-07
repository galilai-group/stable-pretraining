import time
import gymnasium as gym
import lightning as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from cem_optim import CEMOptimizer
from stable_pretraining.methods.pets import PETS

TIP, OBJ, GOAL = slice(14, 17), slice(17, 20), slice(20, 23)


def pusher_reward_fn(trajectory, actions):
    """trajectory: (N, P, H+1, 23), actions: (N, H, 7) -> (N,) mean-over-particles return."""
    tip = trajectory[:, :, 1:, TIP]
    obj = trajectory[:, :, 1:, OBJ]
    goal = trajectory[
        :, :, :1, GOAL
    ]  # exact goal from the start state (it never changes)
    dist = (obj - goal).norm(dim=-1)  # (N, P, H)
    near = (obj - tip).norm(dim=-1)
    ctrl = 0.1 * (actions**2).sum(-1)[:, None, :]  # (N, 1, H)
    return (-dist - 0.5 * near - ctrl).sum(-1).mean(1)


@torch.no_grad()
def one_step_check(pets, S, A, N, device):
    """One-step error on transitions the current model has NOT been trained on."""
    S, A, N = (torch.as_tensor(x, device=device) for x in (S, A, N))
    x = torch.cat([S, A], -1)
    preds = []
    for m in pets.models:
        m.eval()
        out = m.predict(x) if hasattr(m, "predict") else m(x)
        preds.append(out[0])
    delta = N - S
    std = delta.std(0)
    ratio = (torch.stack(preds).mean(0) - delta).pow(2).mean(0).sqrt() / std.clamp_min(
        1e-8
    )
    live = std > 1e-6

    def avg(sl):
        v = ratio[sl][live[sl]]
        return f"{v.mean():.2f}" if len(v) else "n/a (static)"

    print(
        f"  held-out one-step RMSE/std: mean {ratio[live].mean():.2f} | joint vel {avg(slice(7, 14))} "
        f"| tip {avg(TIP)} | object {avg(OBJ)}",
        flush=True,
    )


class ReplayBuffer:
    """Stores (s, a, s') transitions."""

    def __init__(self, state_dim, action_dim, max_size=100000):
        self.states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.actions = np.zeros((max_size, action_dim), dtype=np.float32)
        self.next_states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.ptr, self.size, self.max_size = 0, 0, max_size

    def add(self, state, action, next_state):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.next_states[self.ptr] = next_state
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)


class TransitionDataset(Dataset):
    """Serves the replay buffer's (s, a, s') transitions as dict samples."""

    def __init__(self, buffer):
        n = buffer.size
        self.state = torch.from_numpy(buffer.states[:n])
        self.action = torch.from_numpy(buffer.actions[:n])
        self.next_state = torch.from_numpy(buffer.next_states[:n])

    def __len__(self):
        return len(self.state)

    def __getitem__(self, i):
        return {
            "state": self.state[i],
            "action": self.action[i],
            "next_state": self.next_state[i],
        }


class TransitionData(pl.LightningDataModule):
    """DataModule that wraps the replay buffer for Manager training."""

    def __init__(self, buffer, batch_size):
        super().__init__()
        self.buffer, self.batch_size = buffer, batch_size

    def train_dataloader(self):
        return DataLoader(
            TransitionDataset(self.buffer), batch_size=self.batch_size, shuffle=True
        )


def train_dynamics(pets, buffer, batch_size, epochs, seed, device):
    """Fit the dynamics ensemble on everything in the buffer."""
    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="auto",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    spt.Manager(
        trainer=trainer,
        module=pets,
        data=TransitionData(buffer, batch_size),
        seed=seed,
    )()
    pets.to(device)  # Lightning can move the module back to CPU after fit


def run_pets_pusher():
    env = gym.make("Pusher-v5")
    state_dim, action_dim = (
        env.observation_space.shape[0],
        env.action_space.shape[0],
    )  # 23, 7
    action_low, action_high = env.action_space.low, env.action_space.high  # +-2
    T = 100

    num_models, horizon, num_particles = 5, 25, 20
    num_samples, num_elites, num_iters = 400, 40, 5
    num_random_episodes, num_episodes = 20, 15
    batch_size = 256

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    buffer = ReplayBuffer(state_dim, action_dim, max_size=100000)
    pets = PETS(
        state_dim,
        action_dim,
        num_models=num_models,
        hidden_dim=200,
        optim={
            # AdamW with no weight decay is plain Adam, which the old code used
            "optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 0.0},
            "scheduler": {"type": "ConstantLR", "factor": 1.0},  # UNSURE
        },
    ).to(device)
    cem = CEMOptimizer(
        action_dim, action_high, action_low, horizon, num_samples, num_elites, num_iters
    )

    random_returns, random_moved = [], []
    for _ in range(num_random_episodes):
        state, _ = env.reset()
        obj0, ret, moved = state[OBJ].copy(), 0.0, 0.0
        for _ in range(T):
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, _ = env.step(action)
            buffer.add(state, action, next_state)
            state, ret = next_state, ret + reward
            moved = max(moved, float(np.linalg.norm(state[OBJ] - obj0)))
            if terminated or truncated:
                break
        random_returns.append(ret)
        random_moved.append(moved)
    print(
        f"Random policy: mean return over {T} steps = {np.mean(random_returns):.1f} "
        f"(+/- {np.std(random_returns):.1f}), buffer = {buffer.size}, "
        f"object ever moved in {sum(m > 1e-4 for m in random_moved)}/{num_random_episodes} episodes",
        flush=True,
    )

    returns = []
    for ep in range(num_episodes):
        t0 = time.time()
        print(f"\n--- Starting Episode {ep + 1}/{num_episodes} ---", flush=True)
        if ep > 0:
            lo = buffer.ptr - T
            one_step_check(
                pets,
                buffer.states[lo : buffer.ptr],
                buffer.actions[lo : buffer.ptr],
                buffer.next_states[lo : buffer.ptr],
                device,
            )
        train_dynamics(pets, buffer, batch_size, epochs=50, seed=ep, device=device)

        state, _ = env.reset()
        obj0, episode_reward, moved = state[OBJ].copy(), 0.0, 0.0
        for _ in range(T):
            st = torch.as_tensor(state, dtype=torch.float32, device=device)
            action_np = (
                cem.optimize(st, pets, pusher_reward_fn, num_particles=num_particles)
                .detach()
                .cpu()
                .numpy()
            )
            next_state, reward, terminated, truncated, _ = env.step(action_np)
            buffer.add(state, action_np, next_state)
            state, episode_reward = next_state, episode_reward + reward
            moved = max(moved, float(np.linalg.norm(state[OBJ] - obj0)))
            if terminated or truncated:
                break
        returns.append(episode_reward)
        print(
            f"Episode {ep + 1} Completed | Return: {episode_reward:.2f} | random baseline {np.mean(random_returns):.1f} "
            f"| object moved {moved:.3f} m | {time.time() - t0:.0f}s",
            flush=True,
        )
        print(f"Returns per episode: {np.round(returns, 1).tolist()}")


if __name__ == "__main__":
    run_pets_pusher()
