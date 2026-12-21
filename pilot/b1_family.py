"""B-1 诊断：CLOSR 的零日难度到底由什么决定。

对每个候选零日类 h：训练集合不含 h，测试集包含 h 的全部样本。
记录 OpenAUC、闭集精度，以及 **look-alike 相似度 ρ**——零日样本与最近已知类质心
的平均余弦相似度（ρ 越大，越像"同族变体"，理论上越难拒识）。

期望：OpenAUC 随 ρ 单调下降。若成立，说明原文用 SQL 注入/Heartbleed 两个跨族类
当零日，恰好落在曲线最容易的右端，掩盖了同族零日的失效。
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch as T
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CLOSRNet, TrainCfg, closr_centroids, closr_embed, closr_infer, closr_loss, train  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "cic_sub.csv.gz")
OUT = os.path.join(ROOT, "results")

FAMILY = {
    "DoS-Hulk": "DoS", "DoS-GoldenEye": "DoS", "DoS-slowloris": "DoS", "DoS-Slowhttptest": "DoS",
    "Web-BruteForce": "Web", "Web-XSS": "Web", "Web-SQLi": "Web",
    "DDoS": "other", "PortScan": "other", "Bot": "other", "Heartbleed": "other",
    "FTP-Patator": "other", "SSH-Patator": "other", "Infiltration": "other",
}


def load(max_per_class=15000, benign=30000, seed=0):
    df = pd.read_csv(DATA, low_memory=False)
    lab = df.columns[-1]
    rng = np.random.RandomState(seed)
    parts = []
    for lb, g in df.groupby(lab):
        n = benign if lb == "BENIGN" else max_per_class
        parts.append(g.iloc[rng.choice(len(g), min(n, len(g)), replace=False)])
    df = pd.concat(parts, ignore_index=True)
    y = (df[lab] != "BENIGN").to_numpy(np.int64)
    names = df[lab].to_numpy()
    x = df.drop(columns=[lab]).to_numpy(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, y, names


def run_holdout(x, y, names, holdout, cfg, device, seed=0):
    rng = np.random.RandomState(seed)
    is_h = names == holdout
    known_names = sorted(set(names[~is_h]) - {"BENIGN"})
    cls_map = {"BENIGN": 0}
    for i, n in enumerate(known_names, start=1):
        cls_map[n] = i
    n_classes = 1 + len(known_names)

    tr, te = [], []
    for nm, c in cls_map.items():
        idx = np.where(names == nm)[0]
        rng.shuffle(idx)
        h = int(len(idx) * 0.5)
        tr.append(idx[:h])
        te.append(idx[h:])
    tr = np.concatenate(tr)
    te = np.concatenate(te)
    zd = np.where(is_h)[0]
    if len(zd) > 15000:
        zd = rng.choice(zd, 15000, replace=False)

    sc = StandardScaler().fit(x[tr])
    xtr = sc.transform(x[tr]).astype(np.float32)
    xte = sc.transform(x[te]).astype(np.float32)
    xzd = sc.transform(x[zd]).astype(np.float32)

    ytr = np.array([cls_map[names[i]] for i in tr], dtype=np.int64)
    yte = np.array([cls_map[names[i]] for i in te], dtype=np.int64)

    model = CLOSRNet(xtr.shape[1], n_classes, cfg.d_model, cfg.depth, cfg.d_embed,
                     cfg.dropout).to(device)
    train(model, lambda z, yy: closr_loss(z, yy), xtr, ytr, cfg, device)

    z_tr = closr_embed(model, xtr, device)
    yt = T.as_tensor(ytr, device=device)
    cents = closr_centroids(z_tr, yt, n_classes)

    probs_te, osr_te = closr_infer(closr_embed(model, xte, device), cents)
    probs_zd, osr_zd = closr_infer(closr_embed(model, xzd, device), cents)

    acc = accuracy_score(yte, probs_te.argmax(1).cpu().numpy())
    y_bin = np.concatenate([np.zeros(len(osr_te)), np.ones(len(osr_zd))])
    s_bin = np.concatenate([osr_te.cpu().numpy(), osr_zd.cpu().numpy()])
    auc = roc_auc_score(y_bin, s_bin)

    # look-alike：零日与最近已知类质心的平均余弦
    z_zd = closr_embed(model, xzd, device)
    cos = (z_zd * cents.unsqueeze(0)).sum(-1)          # [N, C]
    rho = float(cos.max(dim=1).values.mean())
    # 零日被判成已知类的比例（不做阈值，直接 argmax）
    pred_zd = probs_zd.argmax(1).cpu().numpy()

    return dict(holdout=holdout, family=FAMILY.get(holdout, "?"),
                n_known=n_classes, acc=float(acc), openset_auc=float(auc),
                open_auc=float(acc * auc), rho=rho,
                zd_pred_known_rate=float((pred_zd != 0).mean()),
                n_train=int(len(tr)), n_zd=int(len(zd)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--holdouts", default="DoS-GoldenEye,DoS-slowloris,Web-XSS,Web-SQLi,"
                                          "PortScan,DDoS,Heartbleed,Bot")
    args = ap.parse_args()

    device = T.device("cuda" if T.cuda.is_available() else "cpu")
    cfg = TrainCfg(epochs=args.epochs, bs=256, lr=1e-3, wd=1e-4, warmup=10,
                   d_model=256, depth=2, d_embed=32)
    x, y, names = load()
    print(f"样本 {x.shape}；类：{pd.Series(names).value_counts().to_dict()}", flush=True)

    wants = [h.strip() for h in args.holdouts.split(",") if h.strip()]
    holdouts = [h for h in wants if (names == h).any()]
    missing = [h for h in wants if h not in holdouts]
    if missing:
        print(f"[跳过] 数据中无此类：{missing}", flush=True)

    rows = []
    for h in holdouts:
        for seed in range(args.seeds):
            r = run_holdout(x, y, names, h, cfg, device, seed=seed)
            r["seed"] = seed
            rows.append(r)
            print(f"  留出 {h:20s} ({r['family']:5s}) OpenAUC={r['open_auc']:.4f} "
                  f"openAUC={r['openset_auc']:.4f} acc={r['acc']:.4f} "
                  f"ρ={r['rho']:.3f} 误判为已知={r['zd_pred_known_rate']:.2f}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "b1_family.json")
    json.dump(rows, open(path, "w"), indent=1, ensure_ascii=False)

    df = pd.DataFrame(rows)
    print("\n=== 按 ρ 排序（ρ 越大越像同族）===")
    cols = ["holdout", "family", "rho", "openset_auc", "open_auc", "acc", "zd_pred_known_rate"]
    print(df.sort_values("rho", ascending=False)[cols].round(4).to_string(index=False))
    if len(df) > 2:
        c = np.corrcoef(df["rho"], df["openset_auc"])[0, 1]
        print(f"\nρ 与 openset_auc 的相关系数 r = {c:.3f}")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
