"""B-1 诊断：CLOSR 的 OOD 分数到底是什么形状？三种打分在同一模型上对比。

对每个留出类，训练一次 CLOSR，然后比较三种打分（值越大越异常）：
  s_paper = −Σ_c P(y=c|x)·cos_c²                    （softmax 加权）
  s_dist  = 1 − max_c cos_c                          （纯"到最近质心的距离"，不看 softmax）
  s_shell = min_c (d_c / r_c),  d_c=(1−cos_c)/2      （B-2：每类按训练集 95 分位定半径，超出壳层才算异常）

同时输出三组样本（良性 / 已知攻击 / 零日）的分数分位数，判断是"重叠"还是"良性自身就散"。
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch as T
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b1_family import FAMILY, load  # noqa: E402
from common import CLOSRNet, TrainCfg, closr_centroids, closr_embed, closr_infer, closr_loss, train  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def qs(x, name):
    q = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {f"{name}_q{int(p*100)}": float(v) for p, v in zip([0.05, 0.25, 0.5, 0.75, 0.95], q)}


def run(x, y, names, holdout, cfg, device, seed=0, radius_q=0.95):
    rng = np.random.RandomState(seed)
    is_h = names == holdout
    known = sorted(set(names[~is_h]) - {"BENIGN"})
    cls = {"BENIGN": 0}
    for i, n in enumerate(known, 1):
        cls[n] = i
    n_classes = 1 + len(known)

    tr, te = [], []
    for nm in cls:
        idx = np.where(names == nm)[0]
        rng.shuffle(idx)
        h = int(len(idx) * 0.5)
        tr.append(idx[:h])
        te.append(idx[h:])
    tr, te = np.concatenate(tr), np.concatenate(te)
    zd = np.where(is_h)[0]
    if len(zd) > 15000:
        zd = rng.choice(zd, 15000, replace=False)

    sc = StandardScaler().fit(x[tr])
    xtr = sc.transform(x[tr]).astype(np.float32)
    xte = sc.transform(x[te]).astype(np.float32)
    xzd = sc.transform(x[zd]).astype(np.float32)
    ytr = np.array([cls[n] for n in names[tr]], dtype=np.int64)

    model = CLOSRNet(xtr.shape[1], n_classes, cfg.d_model, cfg.depth, cfg.d_embed,
                     cfg.dropout).to(device)
    train(model, lambda z, yy: closr_loss(z, yy), xtr, ytr, cfg, device)
    ztr = closr_embed(model, xtr, device)
    cents = closr_centroids(ztr, T.as_tensor(ytr, device=device), n_classes)

    # 每类半径：训练集内 d_c 的高分位
    cos_tr = (ztr * cents.unsqueeze(0)).sum(-1)                 # [N,C]
    d_tr = (1 - cos_tr) / 2
    r = T.tensor([T.quantile(d_tr[ytr == c, c], radius_q) for c in range(n_classes)],
                 device=device) + 1e-6

    groups = {"benign": xte[np.array([cls[n] for n in names[te]]) == 0],
              "known": xte[np.array([cls[n] for n in names[te]]) != 0],
              "zeroday": xzd}

    rows, dists = {}, {}
    for gname, gx in groups.items():
        if len(gx) == 0:
            continue
        z = closr_embed(model, gx, device)
        cos = (z * cents.unsqueeze(0)).sum(-1)
        probs, s_paper = closr_infer(z, cents)
        s_paper = s_paper.cpu().numpy()
        s_dist = (1 - cos.max(1).values).cpu().numpy()
        d_cos = (1 - cos) / 2
        s_shell = (d_cos / r.unsqueeze(0)).min(1).values.cpu().numpy()
        dists[gname] = {"s_paper": s_paper, "s_dist": s_dist, "s_shell": s_shell}
        rows[gname] = {**qs(s_paper, "paper"), **qs(s_dist, "dist"), **qs(s_shell, "shell")}

    # 已知 vs 零日的可分性
    res = {"holdout": holdout, "family": FAMILY.get(holdout, "?"), "n_known": n_classes}
    for key in ("s_paper", "s_dist", "s_shell"):
        a = dists["known"][key]
        b = dists["zeroday"][key]
        yb = np.concatenate([np.zeros(len(a)), np.ones(len(b))])
        res[f"auc_{key}"] = float(roc_auc_score(yb, np.concatenate([a, b])))
    # 良性 vs 零日
    for key in ("s_paper", "s_dist", "s_shell"):
        a = dists["benign"][key]
        b = dists["zeroday"][key]
        yb = np.concatenate([np.zeros(len(a)), np.ones(len(b))])
        res[f"aucb_{key}"] = float(roc_auc_score(yb, np.concatenate([a, b])))
    for g, rw in rows.items():
        res.update({f"{g}_{k}": v for k, v in rw.items()})
    res["radius"] = float(r.mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--holdouts", default="DoS-GoldenEye,Web-XSS,Bot,PortScan")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--out", default="b1_diag.json", help="结果文件名（写到 results/ 下）")
    ap.add_argument("--d-embed", type=int, default=32)
    args = ap.parse_args()

    device = T.device("cuda" if T.cuda.is_available() else "cpu")
    cfg = TrainCfg(epochs=args.epochs, bs=256, lr=1e-3, wd=1e-4, warmup=10,
                   d_model=256, depth=2, d_embed=args.d_embed)
    x, y, names = load()
    rows = []
    for h in [s.strip() for s in args.holdouts.split(",") if (names == s.strip()).any()]:
        for seed in range(args.seeds):
            r = run(x, y, names, h, cfg, device, seed=seed)
            r["seed"] = seed
            rows.append(r)
            # 逐条落盘，避免长任务被超时中断后全部丢失
            os.makedirs(OUT, exist_ok=True)
            json.dump(rows, open(os.path.join(OUT, args.out), "w"),
                      indent=1, ensure_ascii=False)
            print(f"{h:18s} AUC(known|zd): paper={r['auc_s_paper']:.3f} "
                  f"dist={r['auc_s_dist']:.3f} shell={r['auc_s_shell']:.3f} ‖ "
                  f"AUC(benign|zd): paper={r['aucb_s_paper']:.3f} "
                  f"dist={r['aucb_s_dist']:.3f} shell={r['aucb_s_shell']:.3f}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, args.out)
    json.dump(rows, open(p, "w"), indent=1, ensure_ascii=False)

    df = pd.DataFrame(rows)
    print("\n=== 分数分位数（p50 / p95）===")
    for g in ("benign", "known", "zeroday"):
        cols = [f"{g}_paper_q50", f"{g}_paper_q95", f"{g}_dist_q50", f"{g}_dist_q95",
                f"{g}_shell_q50", f"{g}_shell_q95"]
        print(f"[{g}]")
        print(df[["holdout"] + cols].round(4).to_string(index=False))
    print(f"\nsaved -> {p}")


if __name__ == "__main__":
    main()
