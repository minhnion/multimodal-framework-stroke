"""Neural models: FT-Transformer and TabTransformer baselines, text-only head and the multimodal
fusion models. The tabular branch of every fusion model is the official Strokeformer
(strokeformer.py).

Every model maps a batch dict to one logit per row. Batch keys:
  x_num  float32 [B, F_c]   standardised numeric features
  x_cat  int64   [B, F_d]   ordinal codes of categorical features
  tokens float   [B, L, H]  frozen encoder hidden states (text models only)
  mask   bool    [B, L]     True for real tokens
"""

from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import FusionArch, TabularArch
from .strokeformer import StrokeformerEncoder, build as build_strokeformer


# Tabular ---------------------------------------------------------------------------------------
class FeatureTokenizer(nn.Module):
    """Paper eqs. 1-2: categorical embedding lookup and per-feature linear numeric tokens."""

    def __init__(self, n_num: int, cardinalities: list[int], d: int):
        super().__init__()
        s = 1 / math.sqrt(d)
        self.num_weight = nn.Parameter(torch.empty(n_num, d).uniform_(-s, s))
        self.num_bias = nn.Parameter(torch.empty(n_num, d).uniform_(-s, s))
        self.register_buffer("cat_offsets", torch.tensor([0] + list(cardinalities[:-1])).cumsum(0), persistent=False)
        self.cat_embed = nn.Embedding(sum(cardinalities), d)
        nn.init.uniform_(self.cat_embed.weight, -s, s)
        self.cat_bias = nn.Parameter(torch.empty(len(cardinalities), d).uniform_(-s, s))
        self.n_tokens = n_num + len(cardinalities)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        num = self.num_weight[None] * x_num[..., None] + self.num_bias[None]
        cat = self.cat_embed(x_cat + self.cat_offsets[None]) + self.cat_bias[None]
        return torch.cat([num, cat], dim=1)


class ReGLU(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        return a * F.relu(b)


class TransformerBlock(nn.Module):
    """Paper eqs. 5-6: pre-norm MHSA and FFN with residual connections (FT-Transformer block)."""

    def __init__(self, d: int, n_heads: int, attention_dropout: float, ffn_dropout: float, residual_dropout: float):
        super().__init__()
        hidden = int(d * 4 / 3)
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=attention_dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * hidden), ReGLU(), nn.Dropout(ffn_dropout), nn.Linear(hidden, d))
        self.drop = nn.Dropout(residual_dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop(self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)[0])
        return x + self.drop(self.ffn(self.norm2(x)))


class TabularEncoder(nn.Module):
    """FT-Transformer backbone (Gorishniy et al. 2021; paper section 3.2 equations). Returns the
    normalised [CLS] state and all token states."""

    def __init__(self, n_num: int, cardinalities: list[int], arch: TabularArch):
        super().__init__()
        d = arch.d_token
        self.tokenizer = FeatureTokenizer(n_num, cardinalities, d)
        self.cls = nn.Parameter(torch.empty(1, 1, d).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))
        self.blocks = nn.ModuleList([TransformerBlock(d, arch.n_heads, arch.attention_dropout, arch.ffn_dropout,
                                                      arch.residual_dropout) for _ in range(arch.n_blocks)])
        self.norm = nn.LayerNorm(d)
        self.d = d

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_tokens(self.tokenizer(x_num, x_cat))

    def encode_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Transformer part on already tokenized features [B, F, d] (used by the SHAP wrapper)."""
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], dim=1)  # eq. 3: [CLS] prepended
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, 0], x


def mlp_head(d_in: int, hidden: int, dropout: float) -> nn.Sequential:
    """Paper eq. 17: Linear -> ReLU -> Dropout -> Linear (one logit)."""
    return nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))


class TabularModel(nn.Module):
    """FT-Transformer baseline, trained from scratch."""

    uses_text = False

    def __init__(self, n_num: int, cardinalities: list[int], arch: TabularArch):
        super().__init__()
        self.encoder = TabularEncoder(n_num, cardinalities, arch)
        self.head = nn.Sequential(nn.ReLU(), nn.Linear(arch.d_token, 1))

    def forward(self, batch: dict) -> torch.Tensor:
        cls, _ = self.encoder(batch["x_num"], batch["x_cat"])
        return self.head(cls).squeeze(-1)


class TabTransformer(nn.Module):
    """Huang et al. 2020: contextual embeddings of the categorical columns, concatenated with the
    layer-normalised numeric features, then an MLP."""

    uses_text = False

    def __init__(self, n_num: int, cardinalities: list[int], d: int = 32, n_layers: int = 6, n_heads: int = 8,
                 dropout: float = 0.1):
        super().__init__()
        self.register_buffer("cat_offsets", torch.tensor([0] + list(cardinalities[:-1])).cumsum(0), persistent=False)
        self.embed = nn.Embedding(sum(cardinalities), d)
        self.column = nn.Parameter(torch.randn(len(cardinalities), d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.num_norm = nn.LayerNorm(n_num)
        l = len(cardinalities) * d + n_num
        self.mlp = nn.Sequential(nn.Linear(l, 4 * l), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4 * l, 2 * l),
                                 nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * l, 1))

    def forward(self, batch: dict) -> torch.Tensor:
        x = self.embed(batch["x_cat"] + self.cat_offsets[None]) + self.column[None]
        x = self.transformer(x).flatten(1)
        return self.mlp(torch.cat([x, self.num_norm(batch["x_num"])], dim=1)).squeeze(-1)


# Text ------------------------------------------------------------------------------------------
class TextProjection(nn.Module):
    """Paper eq. 10: H_text = H_bert W_text + b_text. The pooled text vector h_pool is the
    projected [CLS] state (first token)."""

    def __init__(self, d_text: int, d_model: int, dropout: float):
        super().__init__()
        self.proj = nn.Linear(d_text, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.drop(self.proj(tokens))
        return h, h[:, 0]


class CrossAttention(nn.Module):
    """Paper eqs. 11-15: multi-head attention of one query vector over the text tokens."""

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

    def forward(self, q: torch.Tensor, kv: torch.Tensor, mask: torch.Tensor, need_weights: bool = False):
        out, w = self.attn(q[:, None], kv, kv, key_padding_mask=~mask, need_weights=need_weights,
                           average_attn_weights=False)
        return out[:, 0], (w[:, :, 0] if w is not None else None)  # weights: [B, heads, L]


class TextOnlyModel(nn.Module):
    """Text-only baseline on frozen encoder states: the fusion head with the tabular query replaced
    by one learned query vector, so the text branch is identical to the multimodal model's."""

    uses_text = True

    def __init__(self, d_text: int, arch: FusionArch):
        super().__init__()
        d = arch.d_model
        self.text = TextProjection(d_text, d, arch.text_dropout)
        self.query = nn.Parameter(torch.randn(d) * 0.02)
        self.cross = CrossAttention(d, arch.n_heads, arch.attention_dropout)
        self.norm = nn.LayerNorm(d)
        self.head = mlp_head(2 * d, arch.head_hidden, arch.head_dropout)

    def forward(self, batch: dict, return_attention: bool = False):
        h_text, h_pool = self.text(batch["tokens"])
        q = self.query[None].expand(len(h_text), -1)
        a, w = self.cross(q, h_text, batch["mask"], need_weights=return_attention)
        logit = self.head(torch.cat([self.norm(q + a), h_pool], dim=1)).squeeze(-1)
        return (logit, w) if return_attention else logit


class MLPTabularEncoder(nn.Module):
    """E9 ablation: a trained MLP in place of the Strokeformer, with its interface: (pooled [B, d],
    tokens [B, 1, d]). Input: numeric features and one embedding per categorical feature."""

    def __init__(self, n_num: int, cardinalities: list[int], arch: FusionArch):
        super().__init__()
        self.emb = nn.ModuleList(nn.Embedding(c, arch.mlp_cat_embedding) for c in cardinalities)
        self.net = nn.Sequential(nn.Linear(n_num + arch.mlp_cat_embedding * len(cardinalities), arch.mlp_hidden),
                                 nn.ReLU(), nn.Dropout(arch.mlp_dropout), nn.Linear(arch.mlp_hidden, arch.mlp_out))
        self.d = arch.mlp_out

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(torch.cat([x_num] + [e(x_cat[:, j]) for j, e in enumerate(self.emb)], dim=1))
        return h, h[:, None]


TAB_ENCODERS = ("pretrained", "random", "mlp")  # E9: Strokeformer (default), random-init frozen blocks, MLP


class _FusionBase(nn.Module):
    """Shared branches. Tabular: the official Strokeformer (pre-trained blocks frozen, as in its own
    fine-tuning); h_tab is its pooled vector (the input of its own head), layer-normalised as its
    head does, then projected (eq. 7). Text: projected frozen encoder states (eq. 10).
    tab (E9 ablations): "random" leaves the frozen blocks at their random initialisation, "mlp"
    replaces the Strokeformer by MLPTabularEncoder."""

    uses_text = True

    def __init__(self, n_num: int, cardinalities: list[int], d_text: int, arch: FusionArch, tab: str = "pretrained"):
        super().__init__()
        if tab not in TAB_ENCODERS:
            raise ValueError(f"unknown tabular encoder {tab}")
        self.encoder = (MLPTabularEncoder(n_num, cardinalities, arch) if tab == "mlp" else
                        StrokeformerEncoder(build_strokeformer(n_num, cardinalities, pretrained=tab == "pretrained")))
        self.tab_norm = nn.LayerNorm(self.encoder.d)
        self.tab_proj = nn.Linear(self.encoder.d, arch.d_model)  # eq. 7
        self.text = TextProjection(d_text, arch.d_model, arch.text_dropout)

    def project_tab(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.tab_proj(self.tab_norm(pooled))

    def tabular(self, batch):
        pooled, tokens = self.encoder(batch["x_num"], batch["x_cat"])
        return self.project_tab(pooled), tokens


class CrossAttentionFusion(_FusionBase):
    """Cross-attention fusion of the paper (section 3.4): h_fuse = [LayerNorm(h_tab + MHCA(h_tab, H_text)) || h_pool]."""

    def __init__(self, n_num, cardinalities, d_text, arch: FusionArch):
        super().__init__(n_num, cardinalities, d_text, arch)
        d = arch.d_model
        self.cross = CrossAttention(d, arch.n_heads, arch.attention_dropout)
        self.norm = nn.LayerNorm(d)
        self.head = mlp_head(2 * d, arch.head_hidden, arch.head_dropout)

    def forward(self, batch: dict, return_attention: bool = False):
        h_tab, _ = self.tabular(batch)
        h_text, h_pool = self.text(batch["tokens"])
        a, w = self.cross(h_tab, h_text, batch["mask"], need_weights=return_attention)
        logit = self.head(torch.cat([self.norm(h_tab + a), h_pool], dim=1)).squeeze(-1)
        return (logit, w) if return_attention else logit


class ConcatFusion(_FusionBase):
    """Feature concatenation: [h_tab || h_pool] -> MLP; the cross-attention model without its
    attention term."""

    def __init__(self, n_num, cardinalities, d_text, arch: FusionArch):
        super().__init__(n_num, cardinalities, d_text, arch)
        self.head = mlp_head(2 * arch.d_model, arch.head_hidden, arch.head_dropout)

    def forward(self, batch: dict) -> torch.Tensor:
        h_tab, _ = self.tabular(batch)
        _, h_pool = self.text(batch["tokens"])
        return self.head(torch.cat([h_tab, h_pool], dim=1)).squeeze(-1)


class ConcatAttnPoolFusion(_FusionBase):
    """E9 ablation, concatenation with a fair text vector: [h_tab || LayerNorm(q + MHA(q, H_text))] with q a
    learned query (the text-only model's pooling) in place of the projected [CLS] state."""

    def __init__(self, n_num, cardinalities, d_text, arch: FusionArch):
        super().__init__(n_num, cardinalities, d_text, arch)
        d = arch.d_model
        self.query = nn.Parameter(torch.randn(d) * 0.02)
        self.cross = CrossAttention(d, arch.n_heads, arch.attention_dropout)
        self.norm = nn.LayerNorm(d)
        self.head = mlp_head(2 * d, arch.head_hidden, arch.head_dropout)

    def forward(self, batch: dict) -> torch.Tensor:
        h_tab, _ = self.tabular(batch)
        h_text, _ = self.text(batch["tokens"])
        q = self.query[None].expand(len(h_text), -1)
        a, _ = self.cross(q, h_text, batch["mask"])
        return self.head(torch.cat([h_tab, self.norm(q + a)], dim=1)).squeeze(-1)


class MedFuseFusion(_FusionBase):
    """MedFuse-style (Hayat et al. 2022), adapted: the modality vectors form a sequence
    [h_tab, h_text] read by an LSTM; its last hidden state feeds the classifier. The text vector is
    the masked mean of the frozen token states, projected."""

    def __init__(self, n_num, cardinalities, d_text, arch: FusionArch):
        super().__init__(n_num, cardinalities, d_text, arch)
        d = arch.d_model
        self.text_vec = nn.Linear(d_text, d)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.head = mlp_head(d, arch.head_hidden, arch.head_dropout)

    def forward(self, batch: dict) -> torch.Tensor:
        h_tab, _ = self.tabular(batch)
        m = batch["mask"].unsqueeze(-1).float()
        mean = (batch["tokens"] * m).sum(1) / m.sum(1).clamp(min=1)
        seq = torch.stack([h_tab, self.text_vec(mean)], dim=1)
        _, (h, _) = self.lstm(seq)
        return self.head(h[-1]).squeeze(-1)


class MMTransFusion(_FusionBase):
    """Multimodal Transformer (MM-Trans, Lyu et al. 2022), adapted as early fusion: a joint
    transformer over [fusion CLS; Strokeformer feature tokens (last block); text tokens] with
    modality embeddings."""

    def __init__(self, n_num, cardinalities, d_text, arch: FusionArch, tab: str = "pretrained"):
        super().__init__(n_num, cardinalities, d_text, arch, tab)
        d = arch.d_model
        self.tok_proj = nn.Linear(self.encoder.d, d)
        self.modality = nn.Parameter(torch.randn(2, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, arch.n_heads, 4 * d, arch.attention_dropout, batch_first=True,
                                           norm_first=True)
        self.joint = nn.TransformerEncoder(layer, arch.mmtrans_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = mlp_head(d, arch.head_hidden, arch.head_dropout)

    def forward(self, batch: dict) -> torch.Tensor:
        _, tab_tokens = self.encoder(batch["x_num"], batch["x_cat"])
        t = self.tok_proj(tab_tokens) + self.modality[0]
        h_text, _ = self.text(batch["tokens"])
        x = torch.cat([self.cls.expand(len(t), -1, -1), t, h_text + self.modality[1]], dim=1)
        keep = torch.cat([torch.ones(len(t), 1 + t.shape[1], dtype=torch.bool, device=t.device), batch["mask"]], dim=1)
        x = self.joint(x, src_key_padding_mask=~keep)
        return self.head(self.norm(x[:, 0])).squeeze(-1)


FUSION_MODELS = {
    "crossattn": CrossAttentionFusion,
    "concat": ConcatFusion,
    "medfuse": MedFuseFusion,
    "mmtrans": MMTransFusion,
    # E9 ablations (specs/03)
    "mmtrans_tabrand": partial(MMTransFusion, tab="random"),
    "mmtrans_tabmlp": partial(MMTransFusion, tab="mlp"),
    "concat_attnpool": ConcatAttnPoolFusion,
}
