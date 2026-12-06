"""Model text -> token ids -> frozen encoder hidden states, cached on disk.

The text encoder is frozen in every experiment (paper section 3.5), so its last-layer hidden states
are computed once per (encoder, text variant, cohort) and stored as one matrix of all tokens plus
row offsets. Training then reads token states instead of running the encoder.

Storage is int8 with a per-dimension affine map (x = q * scale + mu), fitted once per encoder on a
sample of MIMIC token states and shared by every variant and cohort of that encoder. Relative error
is about 1% (cosine 0.99997); the matrix is half the float16 size, small enough to stay in the page
cache, which the shared disk (about 25 MB/s random reads) requires.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLINICAL_PLACEHOLDER, MASK_MARK, RADIOLOGY_PLACEHOLDER, TEXT_CACHE_DIR, TEXT_VARIANTS, Encoder


def stream_texts(df: pd.DataFrame, variant: str) -> tuple[list[str], list[str]]:
    """Clinical and radiology stream of every row (paper eq. 8), placeholder when absent. Variant
    'clinical' / 'radiology' keeps one stream and replaces the other by its placeholder (Table 5)."""
    if variant not in TEXT_VARIANTS:
        raise ValueError(f"unknown text variant {variant}")
    clin = np.where(df["has_clinical"].to_numpy() == 1, df["clinical_text"].fillna("").to_numpy(), CLINICAL_PLACEHOLDER)
    rad = np.where(df["has_radiology"].to_numpy() == 1, df["rad_text"].fillna("").to_numpy(), RADIOLOGY_PLACEHOLDER)
    if variant == "clinical":
        rad = np.full(len(df), RADIOLOGY_PLACEHOLDER, dtype=object)
    elif variant == "radiology":
        clin = np.full(len(df), CLINICAL_PLACEHOLDER, dtype=object)
    return list(clin), list(rad)


def split_budget(n_clin: int, n_rad: int, budget: int) -> tuple[int, int]:
    """Tokens kept from each stream when both do not fit. A stream shorter than half the budget is
    kept whole and the other gets the rest; otherwise each gets half. Plain end truncation of the
    joined text would drop the radiology stream first, and it is the stream that carries the
    neuro-imaging findings."""
    if n_clin + n_rad <= budget:
        return n_clin, n_rad
    half = budget // 2
    if n_clin <= half:
        return n_clin, budget - n_clin
    if n_rad <= budget - half:
        return budget - n_rad, n_rad
    return half, budget - half


def tokenize_rows(tokenizer, clin: list[str], rad: list[str], max_len: int) -> tuple[list[list[int]], list[int]]:
    """[CLS] clinical: <c> [SEP] radiology: <r> [SEP], with the de-identification marker mapped to
    the tokenizer's own mask token. Returns ids and the position of the first [SEP] per row."""
    mask = tokenizer.mask_token
    c_ids = tokenizer([f"clinical: {t}".replace(MASK_MARK, mask) for t in clin], add_special_tokens=False)["input_ids"]
    r_ids = tokenizer([f"radiology: {t}".replace(MASK_MARK, mask) for t in rad], add_special_tokens=False)["input_ids"]
    cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
    budget = max_len - 3
    out, sep_pos = [], []
    for c, r in zip(c_ids, r_ids):
        kc, kr = split_budget(len(c), len(r), budget)
        out.append([cls] + c[:kc] + [sep] + r[:kr] + [sep])
        sep_pos.append(kc + 1)
    return out, sep_pos


def store_dir(encoder_key: str, variant: str, cohort_name: str, root: Path = TEXT_CACHE_DIR) -> Path:
    return Path(root) / encoder_key / variant / cohort_name


# Training reads rows in random order; the shared HDD serves that at about 25 MB/s. A store in use is
# therefore copied ("staged") to this RAM-backed directory, and TokenStore reads the copy when it
# exists and matches. The copy under the disk store stays the reference.
STAGE_ROOT = Path(os.environ.get("STROKE_STAGE_DIR", "/dev/shm/stroke_text_cache"))


def staged_dir(path: Path, root: Path | None = None) -> Path:
    path = Path(path)
    return Path(root or STAGE_ROOT) / path.parent.parent.name / path.parent.name / path.name


def stage_store(path: Path, root: Path | None = None, log=print) -> Path:
    """Copy the states matrix of a finished store to RAM (with its meta.json, used to check the
    copy belongs to this store)."""
    path = Path(path)
    if not (path / "DONE").exists():
        raise FileNotFoundError(f"text store not finished: {path}")
    dst = staged_dir(path, root)
    src = path / "states.i8"
    if (dst / "meta.json").exists() and (dst / "meta.json").read_text() == (path / "meta.json").read_text() \
            and (dst / "states.i8").exists() and (dst / "states.i8").stat().st_size == src.stat().st_size:
        log(f"already staged: {dst}")
        return dst
    need = src.stat().st_size
    free = shutil.disk_usage(dst.parent.parent.parent if dst.parent.parent.parent.exists() else "/dev/shm").free
    if need > free:
        raise OSError(f"not enough room to stage {path}: need {need / 1e9:.1f} GB, free {free / 1e9:.1f} GB")
    dst.mkdir(parents=True, exist_ok=True)
    t = time.time()
    shutil.copyfile(src, dst / "states.i8.tmp")
    (dst / "states.i8.tmp").rename(dst / "states.i8")
    shutil.copyfile(path / "meta.json", dst / "meta.json")
    log(f"staged {path} -> {dst} ({need / 1e9:.1f} GB, {time.time() - t:.0f}s)")
    return dst


def unstage_store(path: Path, root: Path | None = None, log=print) -> None:
    dst = staged_dir(path, root)
    if dst.exists():
        shutil.rmtree(dst)
        log(f"unstaged {dst}")


class TokenStore:
    """Read side of an encoded cohort. Row r of the cohort uses sequence row_seq[r]; identical
    sequences (all eICU rows) are stored once. The matrix is memory-mapped lazily, so a store can be
    handed to DataLoader workers without copying it. get() returns float16 states."""

    def __init__(self, path: Path):
        self.path = Path(path)
        if not (self.path / "DONE").exists():
            raise FileNotFoundError(f"text store not finished: {self.path}")
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.offsets = np.load(self.path / "offsets.npy")
        self.row_seq = np.load(self.path / "row_seq.npy")
        self.ids = np.load(self.path / "ids.npy", allow_pickle=True)
        self.sep_pos = np.load(self.path / "sep_pos.npy")
        self.hidden = int(self.meta["hidden"])
        q = np.load(self.path / "quant.npz")
        self.mu = q["mu"].astype(np.float32)
        self.scale = q["scale"].astype(np.float32)
        self._states = None
        self._input_ids = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_states"] = None
        state["_input_ids"] = None
        return state

    @property
    def states_file(self) -> Path:
        """The staged RAM copy when present and matching this store, else the disk file."""
        local = self.path / "states.i8"
        fast = staged_dir(self.path)
        try:
            if (fast / "meta.json").read_text() == (self.path / "meta.json").read_text() \
                    and (fast / "states.i8").stat().st_size == local.stat().st_size:
                return fast / "states.i8"
        except OSError:
            pass
        return local

    @property
    def states(self) -> np.ndarray:
        if self._states is None:
            self._states = np.memmap(self.states_file, dtype=np.int8, mode="r",
                                     shape=(int(self.offsets[-1]), self.hidden))
        return self._states

    @property
    def input_ids(self) -> np.ndarray:
        if self._input_ids is None:
            self._input_ids = np.load(self.path / "input_ids.npy", mmap_mode="r")
        return self._input_ids

    def seq_len(self, row: int) -> int:
        s = self.row_seq[row]
        return int(self.offsets[s + 1] - self.offsets[s])

    def get(self, row: int) -> np.ndarray:
        s = self.row_seq[row]
        q = self.states[self.offsets[s]:self.offsets[s + 1]]
        return (q.astype(np.float32) * self.scale + self.mu).astype(np.float16)

    def get_ids(self, row: int) -> np.ndarray:
        s = self.row_seq[row]
        return self.input_ids[self.offsets[s]:self.offsets[s + 1]]

    def check_rows(self, ids: np.ndarray) -> None:
        if len(ids) != len(self.ids) or not np.array_equal(np.asarray(ids).astype(str), self.ids.astype(str)):
            raise ValueError(f"{self.path}: rows do not match the cohort")


def quantize(h: np.ndarray, mu: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.clip(np.rint((h - mu) / scale), -127, 127).astype(np.int8)


def fit_quant(states: np.ndarray, quantile: float = 99.999) -> dict:
    """Per-dimension centre and scale so that almost all values map into [-127, 127]."""
    mu = states.mean(0)
    scale = np.percentile(np.abs(states - mu), quantile, axis=0) / 127.0
    return {"mu": mu.astype(np.float32), "scale": np.maximum(scale, 1e-6).astype(np.float32)}


def _load_encoder(encoder: Encoder, device: str):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(encoder.hf_id)
    kw = {}
    if AutoConfig.from_pretrained(encoder.hf_id).model_type == "modernbert":
        kw["reference_compile"] = False  # no torch.compile: plain eager/sdpa forward
    model = AutoModel.from_pretrained(encoder.hf_id, dtype=torch.float32, **kw).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def _batches(lengths: np.ndarray, tokens_per_batch: int):
    """Consecutive index ranges of length-sorted sequences with at most tokens_per_batch padded tokens."""
    i = 0
    while i < len(lengths):
        j = i + 1
        while j < len(lengths) and (j - i + 1) * lengths[j] <= tokens_per_batch:
            j += 1
        yield i, j
        i = j


def _forward(model, encoder: Encoder, seqs: list, pad: int, device):
    import torch

    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad, dtype=torch.long)
    a = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        x[b, :len(s)] = torch.as_tensor(s)
        a[b, :len(s)] = 1
    kwargs = {"input_ids": x.to(device), "attention_mask": a.to(device)}
    if encoder.global_cls:
        g = torch.zeros_like(a)
        g[:, 0] = 1
        kwargs["global_attention_mask"] = g.to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16,
                                         enabled=str(device).startswith("cuda")):
        h = model(**kwargs).last_hidden_state.float()
    if not torch.isfinite(h).all():
        raise FloatingPointError("non-finite hidden states")
    return h.cpu().numpy()


def encode_cohort(df: pd.DataFrame, ids: np.ndarray, encoder: Encoder, variant: str, out: Path,
                  device: str = "cuda", tokens_per_batch: int = 24_000, tokenizer=None, model=None,
                  quant_path: Path | None = None, n_fit: int = 400, log=print) -> TokenStore:
    """Encode every row once and write the store. tokenizer/model can be injected (tests). The
    quantisation map is read from quant_path (default <out>/../../quant.npz, one per encoder) or,
    when missing, fitted on n_fit random sequences of this cohort and saved there."""
    out = Path(out)
    if (out / "DONE").exists():
        return TokenStore(out)
    out.mkdir(parents=True, exist_ok=True)
    quant_path = Path(quant_path) if quant_path is not None else out.parent.parent / "quant.npz"
    if tokenizer is None or model is None:
        tokenizer, model = _load_encoder(encoder, device)
    clin, rad = stream_texts(df, variant)
    t = time.time()
    seqs, sep_pos = tokenize_rows(tokenizer, clin, rad, encoder.max_len)
    uniq: dict[tuple, int] = {}
    row_seq = np.empty(len(seqs), dtype=np.int64)
    useqs, usep = [], []
    for i, s in enumerate(seqs):
        key = tuple(s)
        if key not in uniq:
            uniq[key] = len(useqs)
            useqs.append(s)
            usep.append(sep_pos[i])
        row_seq[i] = uniq[key]
    # Store sequences shortest first: batches are built in that order, so the states file is
    # written sequentially.
    order = np.argsort([len(s) for s in useqs], kind="mergesort")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    useqs = [useqs[k] for k in order]
    usep = [usep[k] for k in order]
    row_seq = rank[row_seq]
    lengths = np.array([len(s) for s in useqs], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(lengths)].astype(np.int64)
    hidden = model.config.hidden_size
    pad = tokenizer.pad_token_id
    log(f"{encoder.key}/{variant}: {len(seqs):,} rows, {len(useqs):,} sequences, {offsets[-1]:,} tokens, "
        f"tokenized in {time.time() - t:.0f}s")
    if quant_path.exists():
        q = dict(np.load(quant_path))
    else:
        pick = np.sort(np.random.default_rng(0).choice(len(useqs), min(n_fit, len(useqs)), replace=False))
        sample = []
        for a, b in _batches(lengths[pick], tokens_per_batch):
            h = _forward(model, encoder, [useqs[k] for k in pick[a:b]], pad, device)
            sample += [h[r, :lengths[k]] for r, k in enumerate(pick[a:b])]
        q = fit_quant(np.concatenate(sample))
        quant_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(quant_path, **q, n_tokens=sum(len(x) for x in sample), source=f"{variant}, {len(pick)} sequences")
        log(f"  fitted int8 map on {len(pick)} sequences -> {quant_path}")
    np.savez(out / "quant.npz", mu=q["mu"], scale=q["scale"])
    t = time.time()
    clipped = 0
    with open(out / "states.i8.tmp", "wb") as fh:
        for i, j in _batches(lengths, tokens_per_batch):
            h = _forward(model, encoder, useqs[i:j], pad, device)
            for b in range(j - i):
                z = (h[b, :lengths[i + b]] - q["mu"]) / q["scale"]
                clipped += int((np.abs(z) > 127.5).sum())
                fh.write(np.clip(np.rint(z), -127, 127).astype(np.int8).tobytes())
            if (i // 5000) != (j // 5000):
                rate = j / (time.time() - t)
                log(f"  {j:,}/{len(useqs):,} sequences, {rate:.0f}/s, eta {(len(useqs) - j) / rate / 60:.1f} min")
    if (out / "states.i8.tmp").stat().st_size != int(offsets[-1]) * hidden:
        raise IOError("states file has the wrong size")
    (out / "states.i8.tmp").rename(out / "states.i8")
    np.save(out / "offsets.npy", offsets)
    np.save(out / "row_seq.npy", row_seq)
    np.save(out / "ids.npy", np.asarray(ids, dtype=object), allow_pickle=True)
    np.save(out / "sep_pos.npy", np.asarray(usep, dtype=np.int64))
    np.save(out / "input_ids.npy", np.concatenate([np.asarray(s, dtype=np.int32) for s in useqs]))
    meta = {"encoder": encoder.key, "hf_id": encoder.hf_id, "variant": variant, "max_len": encoder.max_len,
            "hidden": int(hidden), "dtype": "int8", "n_rows": len(seqs), "n_seqs": len(useqs),
            "n_tokens": int(offsets[-1]), "n_truncated_rows": int(sum(1 for c in useqs if len(c) >= encoder.max_len)),
            "clipped_values": clipped, "seconds": round(time.time() - t, 1),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "DONE").write_text("ok\n")
    log(f"{encoder.key}/{variant}: wrote {out} in {meta['seconds']:.0f}s ({clipped:,} values clipped)")
    return TokenStore(out)
