"""E9 ablations of the main method (trimmed plan, specs/03): random-init Strokeformer blocks, an MLP
tabular encoder, and concatenation with an attention-pooled text vector."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from stroke_exp import classic, report, runner, strokeformer
from stroke_exp.config import MAIN_ENCODER, FusionArch, SETTINGS
from stroke_exp.models import FUSION_MODELS
from stroke_exp.train import collate
from synth import make_processed, make_stores

CARDS = [6, 2, 2, 2]
N_NUM, H = 5, 16
FUS = FusionArch(d_model=16, n_heads=2, head_hidden=16)
FAST = replace(SETTINGS, train=replace(SETTINGS.train, max_epochs=2, patience=2, batch_size=32, num_workers=0,
                                       lr=1e-3))


def _quiet(*_):
    pass


def _batch(b=4, lens=(7, 3, 5, 1), seed=0):
    g = torch.Generator().manual_seed(seed)
    items = [{"i": i, "x_num": torch.randn(N_NUM, generator=g).numpy(), "x_cat": np.array([i % c for c in CARDS]),
              "y": float(i % 2), "tokens": torch.randn(lens[i], H, generator=g).numpy().astype(np.float16)}
             for i in range(b)]
    out = collate(items)
    out["tokens"] = out["tokens"].float()
    return out


def _trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def test_random_init_blocks_are_not_the_checkpoint_and_stay_frozen():
    torch.manual_seed(0)
    rand = FUSION_MODELS["mmtrans_tabrand"](N_NUM, CARDS, H, FUS)
    torch.manual_seed(0)
    pre = FUSION_MODELS["mmtrans"](N_NUM, CARDS, H, FUS)
    ckpt = strokeformer.checkpoint()
    own = rand.encoder.transformer.state_dict()
    blocks = [k for k in own if not torch.equal(own[k], ckpt["transformer." + k])]
    assert blocks  # not the pre-trained weights
    assert not any(p.requires_grad for p in rand.encoder.transformer.parameters())
    assert _trainable(rand) == _trainable(pre)
    torch.manual_seed(0)
    again = FUSION_MODELS["mmtrans_tabrand"](N_NUM, CARDS, H, FUS)
    for k, v in again.encoder.transformer.state_dict().items():  # the run seed fixes the random blocks
        assert torch.equal(v, own[k])
    assert rand.eval()(_batch()).shape == (4,)


def test_mlp_encoder_gives_one_trained_tabular_token():
    torch.manual_seed(0)
    m = FUSION_MODELS["mmtrans_tabmlp"](N_NUM, CARDS, H, FUS)
    b = _batch()
    seen = {}
    m.joint.register_forward_hook(lambda mod, inp, out: seen.setdefault("x", inp[0]))
    m(b).sum().backward()
    assert seen["x"].shape[1] == 1 + 1 + b["tokens"].shape[1]  # [CLS; tabular token; text tokens]
    assert all(p.requires_grad and p.grad is not None for p in m.encoder.parameters())
    assert m.encoder.d == 192


def test_attention_pooled_text_is_not_steered_by_the_tabular_features():
    torch.manual_seed(0)
    m = FUSION_MODELS["concat_attnpool"](N_NUM, CARDS, H, FUS).eval()
    seen = []
    m.cross.register_forward_hook(lambda mod, inp, out: seen.append(out[0].detach()))
    b1 = _batch()
    b2 = dict(b1, x_num=b1["x_num"] + 1.0)
    o1, o2 = m(b1), m(b2)
    torch.testing.assert_close(seen[0], seen[1])  # same text pooling
    assert not torch.allclose(o1, o2)  # the tabular branch still reaches the output


def test_registry():
    assert runner.GROUPS["ablation"] == ["mmtrans_tabrand", "mmtrans_tabmlp", "concat_attnpool"]
    for n in runner.GROUPS["ablation"]:
        e = runner.EXPERIMENTS[n]
        assert e.family == "fusion_nn" and e.encoder == MAIN_ENCODER and e.model == n
        assert n not in report.FUSION_CANDIDATES  # never a main-method candidate
    assert set(runner.GROUPS["ablation"]) <= set(runner.GROUPS["all"])


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("abl")
    processed = make_processed(root / "processed")
    make_stores(processed, root / "text", encoders=(MAIN_ENCODER,))
    return processed, root / "text", root


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(runner, "SETTINGS", FAST)
    monkeypatch.setattr(classic, "N_JOBS", 2)


def test_ablations_train_and_report(tree, tmp_path):
    processed, text, _ = tree
    c = runner.Context(processed_dir=processed, results_dir=tmp_path, text_root=text)
    for n in ("mmtrans", "concat", "mmtrans_tabmlp", "mmtrans_tabrand", "concat_attnpool"):
        runner.run_experiment(n, device="cpu", ctx=c, log=_quiet)
    out = report.write_report(tmp_path, n_boot=30, log=_quiet, with_cohort=False, main_method="mmtrans")
    t7 = out.split("## Table 7. Ablations (E9)")[1].split("\n## ")[0]
    for n in ("mmtrans_tabrand", "mmtrans_tabmlp", "concat", "concat_attnpool"):
        assert f"| {runner.EXPERIMENTS[n].display} |" in t7
    assert f"| {runner.EXPERIMENTS['concat_attnpool'].display} − {runner.EXPERIMENTS['concat'].display} |" in t7
