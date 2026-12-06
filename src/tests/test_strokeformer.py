"""The official Strokeformer: code imported unchanged, checkpoint loaded completely, blocks frozen,
and our wrappers compute exactly what the official forward computes."""

import hashlib
import sys

import numpy as np
import torch

from stroke_exp import strokeformer
from stroke_exp.config import STROKEFORMER_CHECKPOINT, STROKEFORMER_DIR, FusionArch, TrainConfig
from stroke_exp.models import FUSION_MODELS
from stroke_exp.strokeformer import StrokeformerEncoder, StrokeformerModel, build, checkpoint
from stroke_exp.train import RowDataset, fit

N_NUM, CARDS = 23, [6, 2, 2, 2, 2, 2, 2, 2]  # the real feature layout


def _inputs(b=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x_num = torch.randn(b, N_NUM, generator=g)
    x_cat = torch.stack([torch.randint(0, c, (b,), generator=g) for c in CARDS], 1)
    return x_num, x_cat


def test_code_is_the_repository_file():
    mod = strokeformer.official()
    assert STROKEFORMER_DIR.joinpath("FITransformer_model.py").samefile(mod.__file__)
    assert STROKEFORMER_DIR.joinpath("functional.py").samefile(sys.modules["functional"].__file__)


def test_checkpoint_is_loaded_completely():
    raw = torch.load(STROKEFORMER_CHECKPOINT, map_location="cpu", weights_only=True)
    assert len(raw) == 46 and all(k.startswith("transformer.blocks.") for k in raw)
    assert hashlib.md5(STROKEFORMER_CHECKPOINT.read_bytes()).hexdigest() == strokeformer.STROKEFORMER_CHECKPOINT_MD5
    net = build(N_NUM, CARDS)
    own = net.state_dict()
    for k, v in checkpoint().items():
        assert torch.equal(own[k], v), k
    # everything outside the transformer is newly initialised: tokenizer, per-feature MLPs, head
    new = {k.split(".")[0] for k in own if k not in raw}
    assert new == {"feature_tokenizer", "cls_token", "Head"}
    assert len(net.feature_tokenizer.dnn_list) == N_NUM + len(CARDS)


def test_transformer_frozen_rest_trainable():
    net = build(N_NUM, CARDS)
    assert not any(p.requires_grad for p in net.transformer.parameters())
    for part in (net.feature_tokenizer, net.Head):
        assert all(p.requires_grad for p in part.parameters())


def test_wrappers_equal_official_forward():
    torch.manual_seed(5)
    net = build(N_NUM, CARDS).eval()
    torch.manual_seed(5)
    model = StrokeformerModel(N_NUM, CARDS).eval()
    x_num, x_cat = _inputs()
    with torch.no_grad():
        ref = net(x_num, x_cat).squeeze(-1)
        torch.testing.assert_close(model({"x_num": x_num, "x_cat": x_cat}), ref, rtol=0, atol=0)
        enc = StrokeformerEncoder(net)
        pooled, tokens = enc(x_num, x_cat)
        torch.testing.assert_close(net.Head(pooled).squeeze(-1), ref, rtol=0, atol=0)
    assert pooled.shape == (8, 192) and tokens.shape == (8, N_NUM + len(CARDS), 192)
    # pooled = token mean of the first block output + token mean of the last block output
    outs = []
    hooks = [blk["output"].register_forward_hook(lambda m, i, o: outs.append(o)) for blk in net.transformer.blocks]
    with torch.no_grad():
        p2, _ = enc(x_num, x_cat)
    for h in hooks:
        h.remove()
    torch.testing.assert_close(p2, outs[0].mean(1) + outs[-1].mean(1))


def test_onehot_tokens_match_tokenizer():
    net = build(N_NUM, CARDS).eval()
    enc = StrokeformerEncoder(net)
    x_num, x_cat = _inputs()
    oh = torch.cat([torch.nn.functional.one_hot(x_cat[:, j], c).float() for j, c in enumerate(CARDS)], 1)
    with torch.no_grad():
        torch.testing.assert_close(enc.feature_tokens_onehot(x_num, oh, CARDS), net.feature_tokenizer(x_num, x_cat))


def test_training_leaves_pretrained_blocks_unchanged():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    n = 96
    x_num = rng.normal(size=(n, N_NUM)).astype(np.float32)
    x_cat = np.stack([rng.integers(0, c, n) for c in CARDS], 1)
    y = (x_num[:, 0] + rng.normal(scale=0.5, size=n) > 0).astype(np.float32)
    models = [StrokeformerModel(N_NUM, CARDS), FUSION_MODELS["concat"](N_NUM, CARDS, 16, FusionArch(d_model=16, n_heads=2, head_hidden=16))]
    cfg = TrainConfig(max_epochs=2, patience=2, batch_size=16, num_workers=0, lr=1e-3)
    for m in models[:1]:  # tabular-only: train for real
        before = {k: v.clone() for k, v in m.state_dict().items()}
        fit(m, RowDataset(x_num, x_cat, y), RowDataset(x_num, x_cat, y), cfg, (1.0, 1.0), "cpu", 0, log=lambda *_: None)
        after = m.state_dict()
        changed = {k for k in before if not torch.equal(before[k], after[k])}
        assert changed and not any(k.startswith("encoder.transformer.") for k in changed)
        assert any(k.startswith("encoder.feature_tokenizer.") for k in changed) and any(k.startswith("head.") for k in changed)
        for k, v in checkpoint().items():
            assert torch.equal(after["encoder." + k], v)
    # fusion models hold the same frozen blocks
    for k, v in checkpoint().items():
        assert torch.equal(models[1].state_dict()["encoder." + k], v)
        assert not models[1].get_parameter("encoder." + k).requires_grad
