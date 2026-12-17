"""Datasets and the training loop shared by all neural models."""

from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from .config import TrainConfig
from .textenc import TokenStore


class RowDataset(Dataset):
    """Rows of one split. `store_rows` are the rows' positions in the token store (None for
    tabular-only models)."""

    def __init__(self, x_num: np.ndarray, x_cat: np.ndarray, y: np.ndarray | None,
                 store: TokenStore | None = None, store_rows: np.ndarray | None = None):
        self.x_num = np.ascontiguousarray(x_num, dtype=np.float32)
        self.x_cat = np.ascontiguousarray(x_cat, dtype=np.int64)
        self.y = None if y is None else np.asarray(y, dtype=np.float32)
        self.store = store
        self.store_rows = None if store_rows is None else np.asarray(store_rows)
        if store is not None and (self.store_rows is None or len(self.store_rows) != len(self.x_num)):
            raise ValueError("store_rows must give one store row per dataset row")

    def __len__(self) -> int:
        return len(self.x_num)

    def tokens(self, i: int) -> np.ndarray:
        return np.asarray(self.store.get(int(self.store_rows[i])))

    def __getitem__(self, i: int):
        item = {"i": i, "x_num": self.x_num[i], "x_cat": self.x_cat[i]}
        if self.y is not None:
            item["y"] = self.y[i]
        if self.store is not None:
            item["tokens"] = self.tokens(i)
        return item


class MixedTextDataset(RowDataset):
    """Training rows whose text input is drawn anew for every epoch from several sources (E6 modality
    dropout). sources: (store, store row of every dataset row), one per condition; probs: the chance
    of each condition. The draw depends only on (seed, epoch), so a run is reproducible."""

    def __init__(self, x_num: np.ndarray, x_cat: np.ndarray, y: np.ndarray, sources: list[tuple[TokenStore, np.ndarray]],
                 probs, seed: int):
        super().__init__(x_num, x_cat, y, sources[0][0], sources[0][1])
        self.sources = [(st, np.asarray(rows)) for st, rows in sources]
        if any(len(rows) != len(self.x_num) for _, rows in self.sources):
            raise ValueError("every source must give one store row per dataset row")
        if any(st.hidden != self.store.hidden for st, _ in self.sources):
            raise ValueError("sources must share the hidden size")
        self.probs = np.asarray(probs, dtype=float)
        if len(self.probs) != len(self.sources) or not np.isclose(self.probs.sum(), 1.0):
            raise ValueError("one probability per source, summing to 1")
        self.seed = seed
        self.set_epoch(1)

    def set_epoch(self, epoch: int) -> None:
        rng = np.random.default_rng([self.seed, epoch])
        self.source = rng.choice(len(self.sources), size=len(self.x_num), p=self.probs)

    def tokens(self, i: int) -> np.ndarray:
        store, rows = self.sources[self.source[i]]
        return np.asarray(store.get(int(rows[i])))


def collate(items: list[dict]) -> dict:
    out = {
        "i": torch.tensor([it["i"] for it in items]),
        "x_num": torch.from_numpy(np.stack([it["x_num"] for it in items])),
        "x_cat": torch.from_numpy(np.stack([it["x_cat"] for it in items])),
    }
    if "y" in items[0]:
        out["y"] = torch.tensor([it["y"] for it in items], dtype=torch.float32)
    if "tokens" in items[0]:
        lens = [len(it["tokens"]) for it in items]
        L, H = max(lens), items[0]["tokens"].shape[1]
        tok = np.zeros((len(items), L, H), dtype=np.float16)
        mask = np.zeros((len(items), L), dtype=bool)
        for b, it in enumerate(items):
            tok[b, :lens[b]] = it["tokens"]
            mask[b, :lens[b]] = True
        out["tokens"] = torch.from_numpy(tok)
        out["mask"] = torch.from_numpy(mask)
    return out


def to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        v = v.to(device, non_blocking=True)
        out[k] = v.float() if k == "tokens" else v
    return out


def make_loader(ds: RowDataset, batch_size: int, shuffle: bool, num_workers: int, seed: int = 0) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    workers = num_workers if ds.store is not None else 0
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=collate, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), generator=g, persistent_workers=False,
                      prefetch_factor=4 if workers else None)


def weighted_bce(logits: torch.Tensor, y: torch.Tensor, alpha_pos: float, alpha_neg: float) -> torch.Tensor:
    """Paper eq. 19."""
    w = torch.where(y > 0.5, torch.full_like(y, alpha_pos), torch.full_like(y, alpha_neg))
    return F.binary_cross_entropy_with_logits(logits, y, weight=w)


def linear_warmup_schedule(optimizer, warmup_steps: int, total_steps: int):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


OOM_TRIES, OOM_WAIT = 60, 30


def retry_oom(fn, log=print):
    """Run fn(); on CUDA out-of-memory wait and run it again. The GPUs are shared with other jobs
    whose memory use comes and goes, so a full GPU is usually a passing state."""
    for k in range(OOM_TRIES):
        try:
            return fn()
        except torch.OutOfMemoryError:
            if k == OOM_TRIES - 1:
                raise
            torch.cuda.empty_cache()
            log(f"    CUDA out of memory, retry {k + 1}/{OOM_TRIES - 1} in {OOM_WAIT}s")
            time.sleep(OOM_WAIT)


@torch.no_grad()
def predict(model: nn.Module, ds: RowDataset, device, batch_size: int = 64, num_workers: int = 4) -> np.ndarray:
    model.eval()
    out = np.empty(len(ds), dtype=np.float64)
    for batch in make_loader(ds, batch_size, False, num_workers):
        out[batch["i"].numpy()] = retry_oom(
            lambda: torch.sigmoid(model(to_device(batch, device))).double().cpu().numpy())
    return out


def evaluate_loss(model, loader, device, alpha) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total, n, ps, ys = 0.0, 0, [], []
    with torch.no_grad():
        for batch in loader:
            def step():
                b = to_device(batch, device)
                logits = model(b)
                return (weighted_bce(logits, b["y"], *alpha).item(), torch.sigmoid(logits).cpu().numpy(),
                        b["y"].cpu().numpy())
            loss, p, y = retry_oom(step)
            total += loss * len(p)
            n += len(p)
            ps.append(p)
            ys.append(y)
    return total / n, np.concatenate(ys), np.concatenate(ps)


def fit(model: nn.Module, train_ds: RowDataset, val_ds: RowDataset, cfg: TrainConfig, alpha: tuple[float, float],
        device, seed: int, log=print) -> dict:
    """Train with weighted BCE, AdamW and a linear warmup/decay schedule; keep the weights of the
    epoch with the highest validation AUC. Early stop after `patience` epochs without improvement.
    The model ends with the best weights loaded.

    The paper keeps the epoch with the lowest validation loss. At the natural stroke rate the
    positive-class weight is about 5.9, and the weighted validation loss jumps between epochs
    (e.g. 0.57 -> 0.79 -> 0.57) while the validation AUC moves smoothly, so the loss rule often kept
    an epoch with a clearly lower AUC. AUC is the primary metric and the basis of every other
    choice (hyperparameter grids, late fusion weights, encoder and main-method selection)."""
    torch.manual_seed(seed)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    train_loader = make_loader(train_ds, cfg.batch_size, True, cfg.num_workers, seed)
    val_loader = make_loader(val_ds, cfg.eval_batch_size, False, cfg.num_workers)
    total = cfg.max_epochs * len(train_loader)
    sched = linear_warmup_schedule(opt, int(cfg.warmup_frac * total), total)
    best, best_state, history, bad = -math.inf, None, [], 0
    for epoch in range(1, cfg.max_epochs + 1):
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(epoch)  # before the loader starts its workers, which copy the dataset
        model.train()
        t, run, n = time.time(), 0.0, 0
        for batch in train_loader:
            def step():
                opt.zero_grad(set_to_none=True)
                b = to_device(batch, device)
                loss = weighted_bce(model(b), b["y"], *alpha)
                loss.backward()
                if cfg.grad_clip:
                    nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                opt.step()
                return loss.item()
            loss = retry_oom(step, log)
            sched.step()
            run += loss * len(batch["y"])
            n += len(batch["y"])
        val_loss, yv, pv = evaluate_loss(model, val_loader, device, alpha)
        val_auc = roc_auc_score(yv, pv) if 0 < yv.sum() < len(yv) else float("nan")
        history.append({"epoch": epoch, "train_loss": run / n, "val_loss": val_loss, "val_auc": val_auc,
                        "seconds": round(time.time() - t, 1)})
        score = val_auc if np.isfinite(val_auc) else -val_loss  # one-class validation: fall back to the loss
        improved = best_state is None or score > best
        log(f"    epoch {epoch}: train {run / n:.4f}  val {val_loss:.4f}  val AUC {val_auc:.4f}  "
            f"{time.time() - t:.0f}s{'  *' if improved else ''}")
        if improved:
            best, bad, best_epoch = score, 0, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return {"history": history, "best_epoch": best_epoch, "best_val_auc": history[best_epoch - 1]["val_auc"],
            "selected_on": "val_auc"}
