import gymnasium as gym
import lightning as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import stable_pretraining as spt
from cem_optim import CEMOptimizer
from stable_pretraining.methods.pets import PETS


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


def run_pets_pendulum():
    # 1. Initialize Environment
    env = gym.make("Pendulum-v1")
    state_dim = env.observation_space.shape[0]  # 3: [cos(theta), sin(theta), theta_dot]
    action_dim = env.action_space.shape[0]  # 1: [torque]
    action_low = env.action_space.low
    action_high = env.action_space.high

    # 2. Hyperparameters (following PETS paper recommendations for low-dim tasks)
    num_models = 5  # Ensemble size (B)
    horizon = 25  # Planning horizon (H)
    num_particles = 20  # Particle swarm size (P)
    num_samples = 400  # CEM candidate action sequences (N)
    num_elites = 40  # CEM elite sequences kept (M)
    num_iters = 5  # CEM refinement iterations (K)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    buffer = ReplayBuffer(state_dim, action_dim, max_size=50000)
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

    print("Collecting initial random exploration data...")
    for _ in range(3):
        state, _ = env.reset()
        done = False
        while not done:
            action = env.action_space.sample()
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            buffer.add(state, action, next_state)
            state = next_state

    # Define the Reward Function for Particle Trajectories (Pendulum specific)
    def pendulum_reward_fn(trajectory, actions):
        cos_th, sin_th, th_dot = (trajectory[:, :, 1:, i] for i in range(3))
        theta = torch.atan2(sin_th, cos_th)
        u = actions.squeeze(-1)[:, None, :]  # (N, 1, H)
        cost = theta**2 + 0.1 * th_dot**2 + 0.001 * u**2  # (N, P, H)
        return -cost.sum(-1).mean(1)  # (N,)

    # Main Online Training & MPC Loop
    num_episodes = 15
    batch_size = 256
    returns = []
    for ep in range(num_episodes):
        print(f"\n--- Starting Episode {ep + 1}/{num_episodes} ---")

        print("Retraining probabilistic ensemble...")
        train_dynamics(pets, buffer, batch_size, epochs=50, seed=ep, device=device)

        state, _ = env.reset(seed=1000 + ep % 5)
        print(f"start theta = {np.arctan2(state[1], state[0]):.2f}")
        done = False
        episode_reward = 0
        step_count = 0

        while not done and step_count < 200:
            state_tensor = torch.FloatTensor(state).to(device)

            # Plan next action using CEM + TS_inf Particle Propagation
            action_tensor = cem.optimize(
                state_tensor, pets, pendulum_reward_fn, num_particles=num_particles
            )
            action_np = action_tensor.detach().cpu().numpy()

            # Execute action in the real physical environment
            next_state, reward, terminated, truncated, _ = env.step(action_np)
            done = terminated or truncated

            # Store transition in replay buffer
            buffer.add(state, action_np, next_state)

            state = next_state
            episode_reward += reward
            step_count += 1
        returns.append(episode_reward)
        print(
            f"Episode {ep + 1} Completed | Steps: {step_count} | Total Reward: {episode_reward:.2f}"
        )
        print(f"Returns per episode: {np.round(returns, 1).tolist()}")


if __name__ == "__main__":
    run_pets_pendulum()
