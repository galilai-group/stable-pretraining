"""JEPA Implementation.

Adapted from the official LeWM implementation (``jepa.py`` of
https://github.com/lucas-maes/le-wm, MIT License, Copyright (c) 2026 Lucas
Maes; see ``LICENSE`` in this directory and ``THIRD_PARTY_NOTICES.md``).
``einops`` calls were replaced by native reshapes, and the encoder may be a
HuggingFace ViT (CLS token of ``last_hidden_state``, as upstream) or any module
mapping ``(N, C, H, W)`` images to ``(N, D)`` features (e.g. a timm backbone
with ``num_classes=0``).
"""

import sys

import torch
import torch.nn.functional as F
from torch import nn


def detach_clone(v):
    return v.detach().clone() if torch.is_tensor(v) else v


def encode_frames(encoder: nn.Module, pixels: torch.Tensor) -> torch.Tensor:
    """Return one feature vector per image for ``pixels`` of shape (N, C, H, W)."""
    # A HuggingFace model instance implies transformers.modeling_utils is loaded;
    # looking it up avoids importing it for timm/torch encoders.
    hf = sys.modules.get("transformers.modeling_utils")
    if hf is not None and isinstance(encoder, hf.PreTrainedModel):
        output = encoder(pixels, interpolate_pos_encoding=True)
        return output.last_hidden_state[:, 0]  # cls token
    return encoder(pixels)


class JEPA(nn.Module):
    """Joint embedding predictive architecture."""

    def __init__(
        self,
        encoder,
        predictor,
        action_encoder,
        projector=None,
        pred_proj=None,
    ):
        super().__init__()

        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector or nn.Identity()
        self.pred_proj = pred_proj or nn.Identity()

    def encode(self, info):
        """Encode observations and actions into embeddings.

        info: dict with pixels and action keys.
        """
        pixels = info["pixels"].float()
        b = pixels.size(0)
        pixels = pixels.flatten(0, 1)  # flatten for encoding
        pixels_emb = encode_frames(self.encoder, pixels)
        emb = self.projector(pixels_emb)
        info["encoder_emb"] = pixels_emb.unflatten(0, (b, -1))
        info["emb"] = emb.unflatten(0, (b, -1))

        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])

        return info

    def predict(self, emb, act_emb):
        """Predict next state embedding.

        emb: (B, T, D)
        act_emb: (B, T, A_emb).
        """
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(preds.flatten(0, 1))
        preds = preds.unflatten(0, (emb.size(0), -1))
        return preds

    ####################
    ## Inference only ##
    ####################

    def rollout(self, info, action_sequence, history_size: int = 3):
        """Rollout the model given an initial info dict and action sequence.

        pixels: (B, S, T, C, H, W)
        action_sequence: (B, S, T, action_dim)
         - S is the number of action plan samples
         - T is the time horizon.
        """
        assert "pixels" in info, "pixels not in info_dict"
        H = info["pixels"].size(2)
        B, S, T = action_sequence.shape[:3]
        act_0, act_future = torch.split(action_sequence, [H, T - H], dim=2)
        info["action"] = act_0
        n_steps = T - H

        # copy and encode initial info dict
        _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
        _init = self.encode(_init)
        emb = info["emb"] = _init["emb"].unsqueeze(1).expand(B, S, -1, -1)
        _init = {k: detach_clone(v) for k, v in _init.items()}

        # flatten batch and sample dimensions for rollout
        emb = emb.flatten(0, 1).clone()
        act = act_0.flatten(0, 1)
        act_future = act_future.flatten(0, 1)

        # rollout predictor autoregressively for n_steps
        HS = history_size
        for t in range(n_steps):
            act_emb = self.action_encoder(act)
            emb_trunc = emb[:, -HS:]  # (BS, HS, D)
            act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
            pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, T+1, D)

            next_act = act_future[:, t : t + 1, :]  # (BS, 1, action_dim)
            act = torch.cat([act, next_act], dim=1)  # (BS, T+1, action_dim)

        # predict the last state
        act_emb = self.action_encoder(act)  # (BS, T, A_emb)
        emb_trunc = emb[:, -HS:]  # (BS, HS, D)
        act_trunc = act_emb[:, -HS:]  # (BS, HS, A_emb)
        pred_emb = self.predict(emb_trunc, act_trunc)[:, -1:]  # (BS, 1, D)
        emb = torch.cat([emb, pred_emb], dim=1)

        # unflatten batch and sample dimensions
        pred_rollout = emb.unflatten(0, (B, S))
        info["predicted_emb"] = pred_rollout

        return info

    def criterion(self, info_dict: dict):
        """Compute the cost between predicted embeddings and goal embeddings."""
        pred_emb = info_dict["predicted_emb"]  # (B, S, T, D)
        goal_emb = info_dict["goal_emb"]

        # Shared goals need a candidate axis to keep the batch dimensions aligned.
        if goal_emb.ndim == 3:
            goal_emb = goal_emb.unsqueeze(1)
        goal_emb = goal_emb[..., -1:, :].expand_as(pred_emb)

        # return last-step cost per action candidate
        cost = F.mse_loss(
            pred_emb[..., -1:, :],
            goal_emb[..., -1:, :].detach(),
            reduction="none",
        ).sum(dim=tuple(range(2, pred_emb.ndim)))  # (B, S)

        return cost

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor):
        """Compute the cost of action candidates given an info dict with goal and initial state."""
        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
        goal["pixels"] = goal["goal"]

        for k in info_dict:
            if k.startswith("goal_"):
                goal[k[len("goal_") :]] = goal.pop(k)

        goal.pop("action")
        goal = self.encode(goal)

        info_dict["goal_emb"] = goal["emb"]
        info_dict = self.rollout(info_dict, action_candidates)

        cost = self.criterion(info_dict)

        return cost
