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

        The images are encoded once: ``info`` keeps their embeddings as ``emb``.
        """
        B, S, T = action_sequence.shape[:3]
        if "emb" not in info:
            assert "pixels" in info, "pixels not in info_dict"
            emb = self.encode({"pixels": info["pixels"][:, 0]})["emb"].detach()
            info["emb"] = emb.unsqueeze(1)
        info["emb"] = info["emb"][:, :1].expand(-1, S, -1, -1)
        H = info["emb"].size(2)
        assert H <= T, f"{H} context frames need at least {H} actions, got {T}"
        info["action"] = action_sequence[:, :, :H]

        # flatten batch and sample dimensions for rollout
        emb = info["emb"].flatten(0, 1)  # (BS, H, D)
        act_emb = self.action_encoder(action_sequence.flatten(0, 1))  # (BS, T, A_emb)

        # rollout predictor autoregressively
        for t in range(H, T + 1):
            window = slice(max(0, t - history_size), t)
            pred_emb = self.predict(emb[:, window], act_emb[:, window])[:, -1:]
            emb = torch.cat([emb, pred_emb], dim=1)  # (BS, t+1, D)

        # unflatten batch and sample dimensions
        info["predicted_emb"] = emb.unflatten(0, (B, S))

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
        """Compute the cost of action candidates given an info dict with goal and initial state.

        ``info_dict`` keeps the image embeddings, so pass the same one for a whole plan
        and a new one for new images.
        """
        assert "goal" in info_dict, "goal not in info_dict"

        device = next(self.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)

        if "goal_emb" not in info_dict:
            goal = self.encode({"pixels": info_dict["goal"][:, 0]})
            info_dict["goal_emb"] = goal["emb"]

        info_dict = self.rollout(info_dict, action_candidates)

        cost = self.criterion(info_dict)

        return cost
