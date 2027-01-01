"""CrossMAE cross-attention decoder."""

import math

import torch
import torch.nn as nn
from timm.layers import Mlp

from stable_pretraining.backbone import CrossAttention, MAEDecoder

__all__ = ["CrossMAEDecoder"]


class _CrossMAEDecoderBlock(nn.Module):
    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        num_heads: int,
        mlp_ratio: float,
        self_attn: bool,
        drop: float,
        attn_drop: float,
    ):
        super().__init__()
        self.self_attn_enabled = self_attn
        if self_attn:
            from stable_pretraining.backbone import Attention

            self.norm0 = nn.LayerNorm(decoder_dim)
            self.self_attn = Attention(
                decoder_dim,
                num_heads=num_heads,
                attn_drop=attn_drop,
                proj_drop=drop,
            )
        self.norm1 = nn.LayerNorm(decoder_dim)
        self.cross_attn = CrossAttention(
            decoder_dim,
            context_dim=encoder_dim,
            num_heads=num_heads,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.norm2 = nn.LayerNorm(decoder_dim)
        self.mlp = Mlp(
            in_features=decoder_dim,
            hidden_features=int(decoder_dim * mlp_ratio),
            act_layer=nn.GELU,
            drop=drop,
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if self.self_attn_enabled:
            x = x + self.self_attn(self.norm0(x))
        x = x + self.cross_attn(self.norm1(x), context)
        return x + self.mlp(self.norm2(x))


class _FeatureMapMixer(nn.Module):
    def __init__(self, n_maps: int, decoder_depth: int):
        super().__init__()
        self.n_maps = n_maps
        self.linear = nn.Linear(n_maps, decoder_depth, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.linear.weight, mean=0.0, std=1.0 / math.sqrt(self.n_maps))

    def forward(self, feature_maps: list[torch.Tensor]) -> torch.Tensor:
        return self.linear(torch.stack(feature_maps, dim=-1))


class CrossMAEDecoder(MAEDecoder):
    """MAE decoder variant that cross-attends mask queries to encoder tokens."""

    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        output_dim: int,
        num_patches: int,
        grid_size: tuple[int, int],
        depth: int,
        num_heads: int,
        mlp_ratio: float,
        self_attn: bool,
        weight_feature_maps: bool,
        num_feature_maps: int,
        drop: float = 0.0,
        attn_drop: float = 0.0,
    ):
        super().__init__(
            embed_dim=decoder_dim,
            decoder_embed_dim=decoder_dim,
            output_dim=output_dim,
            num_patches=num_patches,
            depth=0,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            pos_embed_type="sincos_2d",
            grid_size=grid_size,
        )
        pos_embed = self.transformer.pos_embed.clone()
        del self.transformer

        self.weight_feature_maps = weight_feature_maps
        self.register_buffer("pos_embed", pos_embed)

        if weight_feature_maps:
            self.feature_mixer = _FeatureMapMixer(num_feature_maps, depth)
            self.context_norms = nn.ModuleList(
                [nn.LayerNorm(encoder_dim) for _ in range(depth)]
            )

        self.blocks = nn.ModuleList(
            [
                _CrossMAEDecoderBlock(
                    encoder_dim=encoder_dim,
                    decoder_dim=decoder_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    self_attn=self_attn,
                    drop=drop,
                    attn_drop=attn_drop,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(decoder_dim)
        self.pred = nn.Linear(decoder_dim, output_dim)
        self.apply(self._init_weights)
        if weight_feature_maps:
            self.feature_mixer.reset_parameters()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        context: torch.Tensor | list[torch.Tensor],
        query_idx: torch.Tensor,
    ) -> torch.Tensor:
        B, n_queries = query_idx.shape
        x = self.mask_token.expand(B, n_queries, -1)
        pos = torch.gather(
            self.pos_embed.expand(B, -1, -1),
            dim=1,
            index=query_idx.unsqueeze(-1).expand(-1, -1, self.pos_embed.shape[-1]),
        )
        x = x + pos

        if self.weight_feature_maps:
            context = self.feature_mixer(context)
            for i, block in enumerate(self.blocks):
                x = block(x, self.context_norms[i](context[..., i]))
        else:
            for block in self.blocks:
                x = block(x, context)

        return self.pred(self.norm(x))
