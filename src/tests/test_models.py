import numpy as np
import pytest
import torch

from stroke_exp.config import FusionArch, TabularArch
from stroke_exp.models import FUSION_MODELS, TabTransformer, TabularEncoder, TabularModel, TextOnlyModel
from stroke_exp.train import collate, linear_warmup_schedule, weighted_bce

CARDS = [6, 2, 2, 2]
N_NUM, H = 5, 16
TAB = TabularArch(d_token=16, n_blocks=2, n_heads=2)
FUS = FusionArch(d_model=16, n_heads=2, head_hidden=16)


def _batch(b=4, lens=(7, 3, 5, 1), seed=0):
    g = torch.Generator().manual_seed(seed)
    items = []
    for i in range(b):
        items.append({"i": i, "x_num": torch.randn(N_NUM, generator=g).numpy(),
                      "x_cat": np.array([i % c for c in CARDS]), "y": float(i % 2),
                      "tokens": torch.randn(lens[i], H, generator=g).numpy().astype(np.float16)})
    out = collate(items)
    out["tokens"] = out["tokens"].float()
    return out


def _models():
    yield "textonly", TextOnlyModel(H, FUS)
    for k, cls in FUSION_MODELS.items():
        yield k, cls(N_NUM, CARDS, H, FUS)


def test_collate_pads_and_masks():
    b = _batch()
    assert b["tokens"].shape == (4, 7, H) and b["mask"].sum(1).tolist() == [7, 3, 5, 1]
    assert (b["tokens"][1, 3:] == 0).all()


@pytest.mark.parametrize("name,model", list(_models()))
def test_text_models_shape_and_padding_invariance(name, model):
    torch.manual_seed(0)
    model.eval()
    b = _batch()
    out = model(b)
    assert out.shape == (4,) and torch.isfinite(out).all()
    # extra padding must not change any prediction
    p = dict(b)
    p["tokens"] = torch.cat([b["tokens"], torch.randn(4, 6, H) * 100], dim=1)
    p["mask"] = torch.cat([b["mask"], torch.zeros(4, 6, dtype=torch.bool)], dim=1)
    torch.testing.assert_close(model(p), out, atol=1e-5, rtol=1e-5)
    # a row's prediction does not depend on the other rows of the batch
    single = {k: v[1:2, :3] if k in ("tokens", "mask") else v[1:2] for k, v in b.items()}
    torch.testing.assert_close(model(single), out[1:2], atol=1e-5, rtol=1e-5)


def test_cross_attention_weights_and_gradients():
    torch.manual_seed(0)
    m = FUSION_MODELS["crossattn"](N_NUM, CARDS, H, FUS).eval()
    b = _batch()
    logit, w = m(b, return_attention=True)
    assert w.shape == (4, FUS.n_heads, 7)
    torch.testing.assert_close(w.sum(-1), torch.ones(4, FUS.n_heads))
    assert (w[~b["mask"][:, None, :].expand_as(w)] == 0).all()
    # the query depends on the tabular data: changing x_num changes the attention
    b2 = dict(b)
    b2["x_num"] = b["x_num"] + 3
    assert not torch.allclose(m(b2, return_attention=True)[1], w)
    m.train()
    b["tokens"].requires_grad_(False)
    loss = weighted_bce(m(b), b["y"], 2.0, 0.5)
    loss.backward()
    ft = m.encoder.feature_tokenizer
    assert ft.num_tokenizer.weight.grad.abs().sum() > 0 and ft.dnn_list[0].layer1.weight.grad.abs().sum() > 0
    assert m.text.proj.weight.grad.abs().sum() > 0 and m.cross.attn.in_proj_weight.grad.abs().sum() > 0
    # the Strokeformer's pre-trained transformer blocks are frozen
    assert all(p.grad is None and not p.requires_grad for p in m.encoder.transformer.parameters())


def test_tabular_models():
    b = _batch()
    for m in (TabularModel(N_NUM, CARDS, TAB), TabTransformer(N_NUM, CARDS, d=8, n_layers=2, n_heads=2)):
        m.eval()
        assert m(b).shape == (4,)
    enc = TabularEncoder(N_NUM, CARDS, TAB)
    cls, tok = enc(b["x_num"], b["x_cat"])
    assert cls.shape == (4, 16) and tok.shape == (4, 1 + N_NUM + len(CARDS), 16)
    torch.testing.assert_close(cls, tok[:, 0])


def test_mmtrans_uses_every_strokeformer_token():
    torch.manual_seed(0)
    m = FUSION_MODELS["mmtrans"](N_NUM, CARDS, H, FUS).eval()
    b = _batch()
    seen = {}
    m.joint.register_forward_hook(lambda mod, inp, out: seen.setdefault("x", inp[0]))
    m(b)
    assert seen["x"].shape[1] == 1 + N_NUM + len(CARDS) + b["tokens"].shape[1]


def test_weighted_bce_and_schedule():
    logits = torch.tensor([0.0, 0.0])
    y = torch.tensor([1.0, 0.0])
    ln2 = float(np.log(2))
    assert weighted_bce(logits, y, 3.0, 1.0).item() == pytest.approx((3 * ln2 + ln2) / 2)
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    s = linear_warmup_schedule(opt, 10, 100)
    lrs = []
    for _ in range(100):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        s.step()
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert lrs[10] == pytest.approx(1.0) and lrs[-1] == pytest.approx(1 / 90)
    assert max(lrs) == pytest.approx(1.0)


def test_word_merging():
    from stroke_exp.analysis import _words
    toks = ["[CLS]", "clinical", ":", "Ġright", "Ġsided", "Ġweak", "ness", ",", "Ġaph", "asia", "[SEP]"]
    w = np.arange(len(toks), dtype=float)
    words, ww = _words(toks, w, 1, len(toks) - 1)
    assert words == ["clinical", ":", "right", "sided", "weakness", ",", "aphasia"]
    assert ww.tolist() == [1, 2, 3, 4, 5 + 6, 7, 8 + 9]
    wp = ["[CLS]", "left", "weak", "##ness", "and", "aph", "##asia", "[SEP]"]
    words, ww = _words(wp, np.ones(len(wp)), 1, len(wp) - 1)
    assert words == ["left", "weakness", "and", "aphasia"] and ww.tolist() == [1, 2, 1, 2]


def test_retry_oom(monkeypatch):
    from stroke_exp import train
    monkeypatch.setattr(train, "OOM_WAIT", 0)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise torch.OutOfMemoryError("full")
        return 7
    assert train.retry_oom(flaky, log=lambda *_: None) == 7 and len(calls) == 3
    monkeypatch.setattr(train, "OOM_TRIES", 2)
    calls.clear()
    with pytest.raises(torch.OutOfMemoryError):
        train.retry_oom(lambda: flaky() if len(calls) < 5 else None, log=lambda *_: None)


def test_fit_keeps_the_epoch_with_the_best_validation_auc(monkeypatch):
    """Selection and early stopping follow the validation AUC, not the validation loss."""
    from stroke_exp import train
    from stroke_exp.config import TrainConfig
    from stroke_exp.train import RowDataset, fit

    aucs = iter([0.70, 0.80, 0.75, 0.79, 0.78, 0.99])  # best at epoch 2; stop after 3 worse epochs
    monkeypatch.setattr(train, "roc_auc_score", lambda y, p: next(aucs))
    states = []
    real_eval = train.evaluate_loss

    def spy(model, loader, device, alpha):
        states.append({k: v.clone() for k, v in model.state_dict().items()})
        return real_eval(model, loader, device, alpha)
    monkeypatch.setattr(train, "evaluate_loss", spy)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    x_num = rng.normal(size=(64, N_NUM)).astype(np.float32)
    x_cat = np.stack([rng.integers(0, c, 64) for c in CARDS], 1)
    y = rng.integers(0, 2, 64).astype(np.float32)
    m = TabularModel(N_NUM, CARDS, TAB)
    cfg = TrainConfig(max_epochs=10, patience=3, batch_size=16, num_workers=0, lr=1e-2)
    info = fit(m, RowDataset(x_num, x_cat, y), RowDataset(x_num, x_cat, y), cfg, (1.0, 1.0), "cpu", 0,
               log=lambda *_: None)
    assert info["best_epoch"] == 2 and len(info["history"]) == 5 and info["best_val_auc"] == 0.80
    for k, v in m.state_dict().items():
        assert torch.equal(v, states[1][k]), k
    assert not all(torch.equal(states[1][k], states[4][k]) for k in states[1])
