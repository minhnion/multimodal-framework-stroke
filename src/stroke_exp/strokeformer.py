"""Strokeformer (Cao et al., PLOS ONE 2025) from its official code and checkpoint.

third_party/Strokeformer holds the authors' repository. Its model file, FITransformer_model.py, is
imported unchanged; nothing here re-implements the network. What the official pipeline (main.py)
does, and what is kept:
  - the network is FITransformer.make_default(n_num_features, cat_cardinalities, d_out=1):
    feature tokens followed by a small per-feature MLP (SimpleDNN), 3 pre-norm transformer blocks
    (d = 192, 8 heads, ReGLU), no [CLS] token; the vector the head reads is the token mean of the
    first block's output plus the token mean of the last block's output (Transformer.forward);
    the head is LayerNorm -> ReLU -> Linear;
  - modelBest/selected_layers.pth (the transformer blocks pre-trained by the authors) is loaded
    with strict=False, so the feature tokenizer, the per-feature MLPs and the head start from their
    own initialisation;
  - the transformer blocks are frozen during fine-tuning; everything else is trained.
Inputs follow the official datasets: z-scored numeric features and 0-based integer codes of the
categorical features (TabularPreprocessor, fitted on the training rows of each fold).
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from functools import lru_cache

import torch
import torch.nn as nn

from .config import STROKEFORMER_CHECKPOINT, STROKEFORMER_CHECKPOINT_MD5, STROKEFORMER_DIR


@lru_cache(maxsize=1)
def official():
    """The official model module (third_party/Strokeformer/FITransformer_model.py)."""
    # the model file does `import functional as rtdlF`: make that name resolve to the repository's
    # own functional.py, and refuse to run on top of an unrelated module called `functional`
    fpath = STROKEFORMER_DIR / "functional.py"
    known = sys.modules.get("functional")
    if known is None:
        spec = importlib.util.spec_from_file_location("functional", fpath)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules["functional"] = mod
    elif getattr(known, "__file__", None) is None or not fpath.samefile(known.__file__):
        raise ImportError(f"a different module named 'functional' is already imported: {known}")
    spec = importlib.util.spec_from_file_location("strokeformer_official_model", STROKEFORMER_DIR / "FITransformer_model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=1)
def checkpoint() -> dict:
    data = STROKEFORMER_CHECKPOINT.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    if md5 != STROKEFORMER_CHECKPOINT_MD5:
        raise ValueError(f"{STROKEFORMER_CHECKPOINT}: md5 {md5}, expected {STROKEFORMER_CHECKPOINT_MD5}")
    return torch.load(STROKEFORMER_CHECKPOINT, map_location="cpu", weights_only=True)


def build(n_num: int, cardinalities: list[int], pretrained: bool = True) -> nn.Module:
    """Official FITransformer with the pre-trained blocks loaded (as main.py) and frozen. pretrained=False
    (E9 ablation): the same network with its blocks left at their random initialisation, still frozen."""
    net = official().FITransformer.make_default(n_num_features=n_num, cat_cardinalities=list(cardinalities), d_out=1)
    if not pretrained:
        for p in net.transformer.parameters():
            p.requires_grad_(False)
        return net
    state = checkpoint()
    result = net.load_state_dict(state, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"Strokeformer checkpoint: unexpected keys {result.unexpected_keys}")
    missing_blocks = [k for k in result.missing_keys if k.startswith("transformer.")]
    if missing_blocks:
        raise ValueError(f"Strokeformer checkpoint does not cover the transformer: {missing_blocks}")
    own = net.state_dict()
    for k, v in state.items():
        if own[k].shape != v.shape or not torch.equal(own[k], v):
            raise ValueError(f"Strokeformer checkpoint tensor {k} was not loaded")
    for p in net.transformer.parameters():  # main.py: freeze the transformer blocks
        p.requires_grad_(False)
    return net


class StrokeformerEncoder(nn.Module):
    """The official network up to the vector its head reads. Returns (pooled [B, 192],
    last-block tokens [B, F, 192]). The unused [CLS] parameter of the official class is left out."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.feature_tokenizer = net.feature_tokenizer
        self.transformer = net.transformer
        self.d = net.feature_tokenizer.d_token

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.from_feature_tokens(self.feature_tokenizer(x_num, x_cat))

    def from_feature_tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens, _, pooled = self.transformer(x)
        return pooled, tokens

    def feature_tokens_onehot(self, x_num: torch.Tensor, x_onehot: torch.Tensor, cardinalities: list[int]) -> torch.Tensor:
        """FeatureTokenizer.forward with one-hot categorical inputs (differentiable, for SHAP):
        the embedding lookup written as a product with the embedding table."""
        ft = self.feature_tokenizer
        num = ft.num_tokenizer(x_num)
        ct = ft.cat_tokenizer
        cats, off = [], 0
        for j, c in enumerate(cardinalities):
            cats.append(x_onehot[:, off:off + c] @ ct.embeddings.weight[off:off + c] + ct.bias[j])
            off += c
        x = torch.cat([num, torch.stack(cats, 1)], dim=1)
        return torch.stack([ft.dnn_list[i](x[:, i, :]) for i in range(ft.total_num_features)], dim=1)


class StrokeformerModel(nn.Module):
    """Tabular-only Strokeformer: official encoder and head; forward equals FITransformer.forward."""

    uses_text = False

    def __init__(self, n_num: int, cardinalities: list[int]):
        super().__init__()
        net = build(n_num, cardinalities)
        self.encoder = StrokeformerEncoder(net)
        self.head = net.Head

    def forward(self, batch: dict) -> torch.Tensor:
        pooled, _ = self.encoder(batch["x_num"], batch["x_cat"])
        return self.head(pooled).squeeze(-1)
