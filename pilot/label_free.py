"""验证 ρ_d 的"无标签估计"：在混入不同比例零日的批次上，ρ̂ 如何变化。

对每个留出类训练一次，然后用不同污染率 π 构造批次（其余为良性），
比较三种无标签估计量与真实 ρ_d 的关系：
  ρ̂_median = median(d_batch) / median(d_benign_ref)
  ρ̂_q90    = q90(d_batch)    / q90(d_benign_ref)
  ρ̂_tail   = frac(d_batch > q95(d_benign_ref))      （尾部质量）

单侧判据：ρ̂<1 说明整批落在已知覆盖区内。
本实验检验这个判据在不同 ρ_d 与不同污染率下是否成立。
"""

import argparse
import json
import os
import sys

import numpy as np
import torch as T
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b1_family import load  # noqa: E402
from common import (CLOSRNet, TrainCfg, closr_centroids, closr_embed, closr_loss,  # noqa: E402
                    train)

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def prepare(x, names, holdout, seed=0):
    rng = np.random.RandomState(seed)
    is_h = names == holdout
    known = sorted(set(names[~is_h]) - {"BENIGN"})
    cls = {"BENIGN": 0}
    for i, n in enumerate(known, 1):
        cls[n] = i
    tr, te = [], []
    for nm in cls:
        idx = np.where(names == nm)[0]
        rng.shuffle(idx)
        h = int(len(idx) * 0.5)
        tr.append(idx[:h])
        te.append(idx[h:])
    tr, te = np.concatenate(tr), np.concatenate(te)
    zd = np.where(is_h)[0]
    sc = StandardScaler().fit(x[tr])
    f = lambda a: sc.transform(x[a]).astype(np.float32)  # noqa: E731
    return (f(tr), np.array([cls[n] for n in names[tr]], dtype=np.int64),
            f(te), np.array([cls[n] for n in names[te]], dtype=np.int64), f(zd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--holdouts", default="Web-BruteForce,Heartbleed,PortScan")
    ap.add_argument("--batch", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()

    device = T.device("cuda" if T.cuda.is_available() else "cpu")
    cfg = TrainCfg(epochs=args.epochs, bs=256, lr=1e-3, wd=1e-4, warmup=10,
                   d_model=256, depth=2, d_embed=32, log_every=30)
    x, y, names = load()
    rows = []

    for h in [s.strip() for s in args.holdouts.split(",") if (names == s.strip()).any()]:
        for seed in range(args.seeds):
            xtr, ytr, xte, yte, xzd = prepare(x, names, h, seed)
            model = CLOSRNet(xtr.shape[1], int(ytr.max()) + 1, cfg.d_model, cfg.depth,
                             cfg.d_embed, cfg.dropout).to(device)
            train(model, lambda z, yy: closr_loss(z, yy), xtr, ytr, cfg, device)
            z_tr = closr_embed(model, xtr, device)
            cents = closr_centroids(z_tr, T.as_tensor(ytr, device=device), int(ytr.max()) + 1)

            def dmin(z):
                cos = (z * cents.unsqueeze(0)).sum(-1)
                return ((1 - cos) / 2).min(1).values

            d_ref = dmin(closr_embed(model, xtr[ytr == 0], device)).cpu().numpy()
            d_ben = dmin(closr_embed(model, xte[yte == 0], device)).cpu().numpy()
            d_zd = dmin(closr_embed(model, xzd, device)).cpu().numpy()
            med_ref, q90_ref = np.median(d_ref), np.quantile(d_ref, 0.90)
            q95_ref = np.quantile(d_ref, 0.95)

            rng = np.random.RandomState(seed * 7 + 1)
            for pi in (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 1.0):
                n_zd = int(round(args.batch * pi))
                n_ben = args.batch - n_zd
                b_ben = rng.choice(d_ben, min(n_ben, len(d_ben)), replace=n_ben > len(d_ben))
                b_zd = rng.choice(d_zd, min(n_zd, len(d_zd)), replace=n_zd > len(d_zd)) \
                    if n_zd else np.array([])
                d_batch = np.concatenate([b_ben, b_zd])
                lab = np.concatenate([np.zeros(len(b_ben)), np.ones(len(b_zd))])

                r_med = np.median(d_batch) / med_ref
                r_q90 = np.quantile(d_batch, 0.90) / q90_ref
                tail = float((d_batch > q95_ref).mean())
                auc = float(roc_auc_score(lab, d_batch)) if 0 < lab.sum() < len(lab) else float("nan")

                rows.append(dict(holdout=h, seed=seed, pi=float(pi),
                                 rho_d=float(np.median(d_zd) / med_ref),
                                 r_hat_median=float(r_med), r_hat_q90=float(r_q90),
                                 tail_mass=float(tail), auc_in_batch=float(auc),
                                 n_zd=int(lab.sum())))
                print(f"{h:16s} seed{seed} π={pi:4.2f}  ρ_d={np.median(d_zd)/med_ref:6.2f} "
                      f"ρ̂_med={r_med:5.2f} ρ̂_q90={r_q90:5.2f} tail={tail:5.3f} "
                      f"AUC={auc:.3f}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "label_free.json")
    json.dump(rows, open(p, "w"), indent=1, ensure_ascii=False)
    print("saved ->", p)


if __name__ == "__main__":
    main()
