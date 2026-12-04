from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor

from ..compat import cast_to_module_dtype
from .mmdit.attention import attention
from .mmdit.bricks import get_norm_layer
from .mmdit.encoders import MLP, MLPEncoder, TimestepEmbeddingEncoder
from .mmdit.modulate_layers import ModulateDiT, apply_gate
from .mmdit.query_batched_attention import AttentionPlan, build_global_attention_plan, query_batched_attention


class IndividualTokenRefinerBlock(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        mlp_act_type: str = "silu",
        qk_norm_type: str = "layer",
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout
        assert self.feat_dim % num_heads == 0, f"feat_dim {self.feat_dim} must be divisible by num_heads {num_heads}"
        self.head_dim = feat_dim // num_heads

        self.mlp_hidden_dim = int(feat_dim * mlp_ratio)

        self.norm1 = get_norm_layer(norm_type="layer")(self.feat_dim, elementwise_affine=True, eps=1e-5)
        self.self_attn_qkv = nn.Linear(feat_dim, feat_dim * 3, bias=qkv_bias)
        self.self_attn_q_norm = get_norm_layer(qk_norm_type)(self.head_dim, elementwise_affine=True, eps=1e-5)
        self.self_attn_k_norm = get_norm_layer(qk_norm_type)(self.head_dim, elementwise_affine=True, eps=1e-5)
        self.self_attn_proj = nn.Linear(feat_dim, feat_dim, bias=qkv_bias)

        self.norm2 = get_norm_layer(norm_type="layer")(self.feat_dim, elementwise_affine=True, eps=1e-5)

        self.mlp = MLP(in_dim=feat_dim, feat_dim=self.mlp_hidden_dim, act_type=mlp_act_type, drop=dropout)

        self.adaLN_modulation = ModulateDiT(feat_dim=feat_dim, factor=2, act_type="silu")

    def forward(self, x: Tensor, c: Tensor, attn_mask: Optional[Tensor] = None,
                attention_plan: Optional[AttentionPlan] = None,
                mask_sanitized: bool = False) -> Tensor:
        if attention_plan is not None and self.training:
            raise ValueError("An attention plan requires evaluation mode")
        dtype = self.self_attn_qkv.weight.dtype
        gate_msa, gate_mlp = self.adaLN_modulation(c).chunk(2, dim=-1)
        qkv = self.self_attn_qkv(self.norm1(x).to(dtype))
        q, k, v = rearrange(qkv, "B L (K H D) -> K B L H D", K=3, H=self.num_heads)
        # Apply QK-Norm if needed
        q = self.self_attn_q_norm(q).to(v)
        k = self.self_attn_k_norm(k).to(v)
        # Self-Attention
        attn = (attention(q, k, v, mode="torch", attn_mask=attn_mask, mask_sanitized=mask_sanitized)
                if attention_plan is None
                else query_batched_attention(q, k, v, attention_plan))
        x = x.float() + apply_gate(self.self_attn_proj(attn), gate_msa.float())
        # FFN Layer
        x = x + apply_gate(self.mlp(self.norm2(x).to(dtype)).float(), gate_mlp.float())
        # Upstream accumulates in float32; restore the weight dtype on the way out
        # so a bfloat16 model keeps its activations in bfloat16.
        return x.to(dtype=dtype)


class IndividualTokenRefiner(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        num_heads: int,
        num_layers: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        mlp_act_type: str = "silu",
        qk_norm_type: str = "layer",
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                IndividualTokenRefinerBlock(
                    feat_dim=feat_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    mlp_act_type=mlp_act_type,
                    qk_norm_type=qk_norm_type,
                    qkv_bias=qkv_bias,
                )
                for _ in range(num_layers)
            ]
        )

    def prepare_attention(
        self,
        seq_len: int,
        mask: Optional[Tensor],
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
        attention_query_chunk_size: Optional[int] = None,
    ):
        """Build time-invariant refiner attention mask or plan once per sampling run."""
        if attention_query_chunk_size is not None and not self.training:
            plan = build_global_attention_plan(
                seq_len, chunk_size=attention_query_chunk_size, valid_tokens=mask, device=device
            )
            return None, plan
        self_attn_mask = None
        if mask is not None:
            batch_size = mask.shape[0]
            mask = mask.to(device)
            self_attn_mask_1 = mask.view(batch_size, 1, 1, seq_len).repeat(1, 1, seq_len, 1)
            self_attn_mask_2 = self_attn_mask_1.transpose(2, 3)
            self_attn_mask = (self_attn_mask_1 & self_attn_mask_2).bool()
            L = self_attn_mask.size(-1)
            diag = torch.eye(L, dtype=torch.bool, device=self_attn_mask.device).view(1, 1, L, L)
            all_false = ~self_attn_mask.any(dim=-1, keepdim=False)
            all_false = all_false.unsqueeze(-1).expand(-1, -1, -1, L)
            self_attn_mask = torch.where(all_false, diag.expand_as(self_attn_mask), self_attn_mask)
            mask_dtype = dtype if dtype is not None else torch.float
            self_attn_mask = torch.where(
                self_attn_mask,
                torch.zeros_like(self_attn_mask, dtype=mask_dtype),
                torch.full_like(self_attn_mask, float("-inf"), dtype=mask_dtype),
            )
        return self_attn_mask, None

    def forward(
        self,
        x: Tensor,
        c: Tensor,
        mask: Optional[Tensor] = None,
        attention_query_chunk_size: Optional[int] = None,
        precomputed_mask: Optional[Tensor] = None,
        precomputed_plan: Optional[AttentionPlan] = None,
    ) -> Tensor:
        if precomputed_plan is not None:
            for block in self.blocks:
                x = block(x, c, attention_plan=precomputed_plan)
            return x
        if precomputed_mask is not None:
            for block in self.blocks:
                x = block(x, c, precomputed_mask, mask_sanitized=True)
            return x
        self_attn_mask, plan = self.prepare_attention(
            x.shape[1], mask, x.device, dtype=x.dtype,
            attention_query_chunk_size=attention_query_chunk_size,
        )
        if plan is not None:
            for block in self.blocks:
                x = block(x, c, attention_plan=plan)
            return x
        for block in self.blocks:
            x = block(x, c, self_attn_mask, mask_sanitized=True)
        return x


class SingleTokenRefiner(nn.Module):
    def __init__(
        self,
        input_dim: int,
        feat_dim: int,
        num_heads: int,
        num_layers: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        mlp_act_type: str = "silu",
        qk_norm_type: str = "layer",
        qkv_bias: bool = True,
        attn_mode: str = "torch",
        **kwargs,
    ) -> None:
        super().__init__()
        self.attn_mode = attn_mode
        assert self.attn_mode == "torch", "Only support 'torch' mode for token refiner."

        self.input_embedder = nn.Linear(input_dim, feat_dim, bias=True)
        self.context_encoder = MLPEncoder(
            in_dim=feat_dim,
            feat_dim=feat_dim,
            num_layers=2,
            act_type=mlp_act_type,
        )
        self.timestep_encoder = TimestepEmbeddingEncoder(
            embedding_dim=feat_dim,
            feat_dim=feat_dim,
            act_type=mlp_act_type,
        )

        self.individual_token_refiner = IndividualTokenRefiner(
            feat_dim=feat_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            mlp_act_type=mlp_act_type,
            qk_norm_type=qk_norm_type,
            qkv_bias=qkv_bias,
        )

    def prepare_context(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        attention_query_chunk_size: Optional[int] = None,
    ) -> dict:
        """Precompute time-invariant embeddings and attention masks across ODE steps."""
        if mask is None:
            context_aware_representations = x.mean(dim=1)
        else:
            mask_float = mask.float().unsqueeze(-1)
            denom = mask_float.sum(dim=1).clamp_min(1e-5)
            context_aware_representations = (x * mask_float).sum(dim=1) / denom
        context_aware_representations = cast_to_module_dtype(context_aware_representations, self.context_encoder)
        context_aware_representations = self.context_encoder(context_aware_representations).unsqueeze(1)

        embedded_x = self.input_embedder(cast_to_module_dtype(x, self.input_embedder))
        refiner_mask, refiner_plan = self.individual_token_refiner.prepare_attention(
            embedded_x.shape[1],
            mask,
            embedded_x.device,
            dtype=embedded_x.dtype,
            attention_query_chunk_size=attention_query_chunk_size,
        )
        return {
            "x": embedded_x,
            "context_rep": context_aware_representations,
            "attn_mask": refiner_mask,
            "attention_plan": refiner_plan,
        }

    def forward(
        self,
        x: Tensor,
        t: Tensor,
        mask: Optional[Tensor] = None,
        attention_query_chunk_size: Optional[int] = None,
        prepared: Optional[dict] = None,
    ) -> Tensor:
        t = cast_to_module_dtype(t, self.timestep_encoder)
        timestep_aware_representations = self.timestep_encoder(t)

        if prepared is not None:
            c = timestep_aware_representations + prepared["context_rep"]
            return self.individual_token_refiner(
                prepared["x"],
                c,
                precomputed_mask=prepared["attn_mask"],
                precomputed_plan=prepared["attention_plan"],
            )

        if mask is None:
            context_aware_representations = x.mean(dim=1)
        else:
            mask_float = mask.float().unsqueeze(-1)
            denom = mask_float.sum(dim=1).clamp_min(1e-5)
            context_aware_representations = (x * mask_float).sum(dim=1) / denom
        context_aware_representations = cast_to_module_dtype(context_aware_representations, self.context_encoder)
        context_aware_representations = self.context_encoder(context_aware_representations).unsqueeze(1)
        c = timestep_aware_representations + context_aware_representations

        x = cast_to_module_dtype(x, self.input_embedder)
        x = self.input_embedder(x)

        x = self.individual_token_refiner(x, c, mask, attention_query_chunk_size=attention_query_chunk_size)

        return x
