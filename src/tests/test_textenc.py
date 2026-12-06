import numpy as np
import pandas as pd
import pickle
import pytest
import torch

from stroke_exp.config import CLINICAL_PLACEHOLDER, RADIOLOGY_PLACEHOLDER, Encoder
from stroke_exp.textenc import TokenStore, encode_cohort, split_budget, stream_texts, tokenize_rows
from synth import tiny_encoder


@pytest.mark.parametrize("nc,nr,budget,expect", [
    (10, 20, 100, (10, 20)),      # fits
    (30, 200, 100, (30, 70)),     # short clinical kept whole
    (200, 30, 100, (70, 30)),     # short radiology kept whole
    (200, 200, 101, (50, 51)),    # both long: halves
    (50, 60, 100, (50, 50)),      # clinical exactly half
])
def test_split_budget(nc, nr, budget, expect):
    kc, kr = split_budget(nc, nr, budget)
    assert (kc, kr) == expect
    assert kc <= nc and kr <= nr and kc + kr <= budget


def _frame():
    return pd.DataFrame({
        "clinical_text": ["chief complaint: weakness [MASK] noted", "", "fever"],
        "rad_text": ["examination: ct head impression: bleed", "examination: ct head impression: normal", ""],
        "has_clinical": [1, 0, 1],
        "has_radiology": [1, 1, 0],
    })


def test_stream_texts_variants():
    df = _frame()
    c, r = stream_texts(df, "both")
    assert c == ["chief complaint: weakness [MASK] noted", CLINICAL_PLACEHOLDER, "fever"]
    assert r[2] == RADIOLOGY_PLACEHOLDER
    c, r = stream_texts(df, "clinical")
    assert r == [RADIOLOGY_PLACEHOLDER] * 3 and c[0].startswith("chief")
    c, r = stream_texts(df, "radiology")
    assert c == [CLINICAL_PLACEHOLDER] * 3 and r[1].endswith("normal")
    with pytest.raises(ValueError):
        stream_texts(df, "neither")


def test_tokenize_layout_and_mask_token():
    tok, _ = tiny_encoder()
    df = _frame()
    ids, sep = tokenize_rows(tok, *stream_texts(df, "both"), max_len=64)
    first = ids[0]
    assert first[0] == tok.cls_token_id and first[-1] == tok.sep_token_id
    assert first[sep[0]] == tok.sep_token_id
    assert tok.mask_token_id in first  # [MASK] marker -> the tokenizer's mask token
    text = tok.decode(first)
    assert text.startswith("[CLS] clinical : chief complaint") and "[SEP] radiology : examination" in text
    assert tok.decode(ids[1]).startswith("[CLS] clinical : no clinical history [SEP] radiology")
    # truncation keeps both streams and the layout
    long = pd.DataFrame({"clinical_text": ["word " * 500], "rad_text": ["scan " * 500], "has_clinical": [1],
                         "has_radiology": [1]})
    ids, sep = tokenize_rows(tok, *stream_texts(long, "both"), max_len=100)
    assert len(ids[0]) == 100 and ids[0][sep[0]] == tok.sep_token_id
    assert 40 < sep[0] < 60


def test_encode_store_roundtrip(tmp_path):
    tok, model = tiny_encoder()
    df = pd.concat([_frame(), _frame().iloc[[1]]], ignore_index=True)  # row 3 duplicates row 1
    ids = np.array([10, 11, 12, 13])
    enc = Encoder("tiny", "Tiny", "none", 64)
    store = encode_cohort(df, ids, enc, "both", tmp_path / "s", device="cpu", tokenizer=tok, model=model,
                          tokens_per_batch=40, quant_path=tmp_path / "quant.npz", log=lambda *_: None)
    assert (tmp_path / "quant.npz").exists() and store.meta["dtype"] == "int8"
    assert store.meta["clipped_values"] == 0  # the map was fitted on these sequences
    assert store.meta["n_rows"] == 4 and store.meta["n_seqs"] == 3
    assert store.row_seq[1] == store.row_seq[3]
    store.check_rows(ids)
    with pytest.raises(ValueError):
        store.check_rows(ids[::-1])
    seqs, _ = tokenize_rows(tok, *stream_texts(df, "both"), max_len=64)
    for r in range(4):
        x = torch.tensor([seqs[r]])
        with torch.no_grad():
            h = model(input_ids=x).last_hidden_state[0].numpy()
        assert store.seq_len(r) == len(seqs[r])
        assert np.array_equal(store.get_ids(r), seqs[r])
        g = store.get(r).astype(np.float32)
        assert g.shape == h.shape
        assert np.linalg.norm(g - h) / np.linalg.norm(h) < 0.02  # int8 storage error
        assert np.abs(g - h).max() <= store.scale.max() * 0.51 + 1e-3
    # pickling (DataLoader workers) must not carry the memory map
    clone = pickle.loads(pickle.dumps(store))
    assert clone._states is None and np.array_equal(clone.get(0), store.get(0))
    # finished store is reused, not rebuilt
    again = encode_cohort(df, ids, enc, "both", tmp_path / "s", device="cpu", tokenizer=None, model=None)
    assert again.meta["created"] == store.meta["created"]
    # a second store of the same encoder reuses the saved map
    other = encode_cohort(df.iloc[:2], ids[:2], enc, "clinical", tmp_path / "c", device="cpu", tokenizer=tok,
                          model=model, quant_path=tmp_path / "quant.npz", log=lambda *_: None)
    np.testing.assert_array_equal(other.scale, store.scale)


def test_quantize_roundtrip():
    from stroke_exp.textenc import fit_quant, quantize
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (5000, 8)).astype(np.float32) * np.array([1, 10, 0.1, 1, 1, 5, 1, 0], dtype=np.float32)
    q = fit_quant(x)
    z = quantize(x, q["mu"], q["scale"])
    assert z.dtype == np.int8 and z.min() >= -127
    back = z.astype(np.float32) * q["scale"] + q["mu"]
    assert np.all(np.abs(back - x)[:, :7] <= q["scale"][:7] * 0.5 + 1e-6 + (np.abs(x - q["mu"])[:, :7] > 127 * q["scale"][:7]) * 1e3)
    assert np.allclose(back[:, 7], 0, atol=1e-5)  # constant dimension


def test_unfinished_store_is_refused(tmp_path):
    (tmp_path / "x").mkdir()
    with pytest.raises(FileNotFoundError):
        TokenStore(tmp_path / "x")


def test_staged_copy_is_used_only_when_it_matches(tmp_path, monkeypatch):
    from stroke_exp import textenc
    tok, model = tiny_encoder()
    df = _frame()
    enc = Encoder("tiny", "Tiny", "none", 64)
    path = tmp_path / "text" / "tiny" / "both" / "mimic_stroke"
    store = encode_cohort(df, np.array([1, 2, 3]), enc, "both", path, device="cpu", tokenizer=tok, model=model,
                          quant_path=tmp_path / "q.npz", log=lambda *_: None)
    monkeypatch.setattr(textenc, "STAGE_ROOT", tmp_path / "ram")
    assert store.states_file == path / "states.i8"
    dst = textenc.stage_store(path, log=lambda *_: None)
    assert dst == tmp_path / "ram" / "tiny" / "both" / "mimic_stroke"
    fresh = TokenStore(path)
    assert fresh.states_file == dst / "states.i8"
    np.testing.assert_array_equal(fresh.get(0), store.get(0))
    (dst / "meta.json").write_text("{}")  # copy of another store: ignored
    assert TokenStore(path).states_file == path / "states.i8"
    textenc.unstage_store(path, log=lambda *_: None)
    assert not dst.exists() and TokenStore(path).states_file == path / "states.i8"
