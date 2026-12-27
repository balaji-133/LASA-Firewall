"""Training loops (teacher fine-tuning, student knowledge distillation),
temperature calibration and the embedding-space novelty detector.

Loss (Eq. 10):  L = beta * CE(y, softmax(z_s))
                  + (1 - beta) * T^2 * KL( softmax(z_t / T) || softmax(z_s / T) )
With beta = 1 (no teacher logits) this reduces to plain cross-entropy, which is
how the teacher and the "without knowledge distillation" student are trained.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from transformers import get_linear_schedule_with_warmup


def _batches(n, bs, rng=None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


@torch.no_grad()
def predict(model, X, device, batch_size=256, embeddings=False):
    model.eval()
    logits, embs = [], []
    amp = device.type == "cuda"
    for b in _batches(len(X), batch_size):
        xb = torch.from_numpy(X[b]).to(device)
        with torch.autocast(device.type, enabled=amp, dtype=torch.float16):
            lg, e = model(xb, return_embedding=True)
        logits.append(lg.float().cpu())
        if embeddings:
            embs.append(e.float().cpu())
    out = {"logits": torch.cat(logits).numpy()}
    if embeddings:
        out["emb"] = torch.cat(embs).numpy()
    return out


def kd_loss(zs, y, zt, beta, T):
    ce = F.cross_entropy(zs, y)
    if zt is None:
        return ce
    kl = F.kl_div(F.log_softmax(zs / T, -1), F.softmax(zt / T, -1), reduction="batchmean") * T * T
    return beta * ce + (1 - beta) * kl


def fit(model, data, mcfg, device, seed, logger, tag, teacher_logits=None, kd=None):
    """Train with AdamW + linear warm-up/decay; early stopping on validation loss."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    Xtr, ytr = data["X_train"], data["y_train"].astype(np.int64)
    Xva, yva = data["X_val"], data["y_val"].astype(np.int64)
    bs, epochs = int(mcfg["batch_size"]), int(mcfg["epochs"])
    steps = epochs * math.ceil(len(Xtr) / bs)
    # pretrained encoder body: paper LR; newly initialised tokenizer + head: LR x new_layer_lr_mult
    lr = float(mcfg["lr"])
    body = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    new = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr},
                             {"params": new, "lr": lr * float(mcfg["new_layer_lr_mult"])}],
                            weight_decay=float(mcfg["weight_decay"]))
    sched = get_linear_schedule_with_warmup(opt, int(mcfg["warmup_ratio"] * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    beta = kd["beta"] if (kd and teacher_logits is not None) else 1.0
    T = kd["temperature"] if kd else 1.0
    zt_all = torch.from_numpy(teacher_logits).float() if teacher_logits is not None else None
    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.perf_counter(), 0.0, 0
        for b in _batches(len(Xtr), bs, rng):
            xb = torch.from_numpy(Xtr[b]).to(device)
            yb = torch.from_numpy(ytr[b]).to(device)
            zt = zt_all[b].to(device) if zt_all is not None else None
            with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
                zs = model(xb)
            loss = kd_loss(zs.float(), yb, zt, beta, T)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(b)
            n += len(b)
        lv = predict(model, Xva, device)["logits"]
        vloss = float(F.cross_entropy(torch.from_numpy(lv), torch.from_numpy(yva)))
        vacc = float((lv.argmax(1) == yva).mean())
        hist.append({"epoch": ep, "train_loss": tot / n, "val_loss": vloss, "val_acc": vacc,
                     "seconds": time.perf_counter() - t0})
        logger.info(f"  {tag} epoch {ep}/{epochs} train_loss={tot / n:.4f} val_loss={vloss:.4f} "
                    f"val_acc={vacc:.4f} ({hist[-1]['seconds']:.0f}s)")
        if vloss < best - 1e-6:
            best, bad = vloss, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= int(mcfg["patience"]):
                logger.info(f"  {tag} early stopping at epoch {ep}")
                break
    model.load_state_dict(best_state)
    best_ep = min(hist, key=lambda h: h["val_loss"])["epoch"]
    return {"history": hist, "best_epoch": best_ep, "best_val_loss": best}


# ---------------------------------------------------------------- calibration
def fit_temperature(logits_val, y_val) -> float:
    """Temperature scaling (Guo et al., 2017): minimise validation NLL over T."""
    from scipy.optimize import minimize_scalar
    z = torch.from_numpy(logits_val).double()
    y = torch.from_numpy(y_val.astype(np.int64))

    def nll(logT):
        return float(F.cross_entropy(z / math.exp(logT), y))
    r = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(math.exp(r.x))


def softmax_p1(logits, T=1.0):
    z = logits / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e[:, 1] / e.sum(axis=1)).astype(np.float64)


# -------------------------------------------------------------------- novelty
class NoveltyDetector:
    """Class-conditional Mahalanobis distance in the student [CLS] space
    (shared Ledoit-Wolf covariance, Lee et al. 2018). The score is the ECDF of
    the validation-partition distances, so novelty = 0.9 means the unit is
    further from both class centroids than 90 % of validation units."""

    def fit(self, emb_train, y_train, emb_val, shrinkage=True):
        self.means = np.stack([emb_train[y_train == c].mean(0) for c in (0, 1)])
        centered = emb_train - self.means[y_train]
        cov = LedoitWolf().fit(centered) if shrinkage else None
        self.prec = cov.precision_ if cov is not None else np.linalg.pinv(np.cov(centered.T))
        self.ref = np.sort(self.distance(emb_val))
        return self

    def distance(self, emb):
        d = [np.einsum("ij,jk,ik->i", emb - m, self.prec, emb - m) for m in self.means]
        return np.sqrt(np.clip(np.min(np.stack(d), 0), 0, None))

    def score(self, emb):
        return np.searchsorted(self.ref, self.distance(emb)) / len(self.ref)

    def state(self):
        return {"means": self.means, "prec": self.prec, "ref": self.ref}

    @classmethod
    def from_state(cls, s):
        o = cls()
        o.means, o.prec, o.ref = s["means"], s["prec"], s["ref"]
        return o
