"""在 Edge-IIoTset（2022，14 类）上复跑 ρ_d 诊断。

复用 b1_diag.run 的训练/打分逻辑，只替换数据加载。
剔除 frame.time / ip.src_host / ip.dst_host：这三列在原始 CSV 里是时间与主机身份，
保留会让同一设备的样本在特征空间里聚成簇，人为压低类间距离。

用法：
  python edge_diag.py --epochs 60 --seeds 1 --holdouts Ransomware,DDoS_UDP,MITM
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b1_diag  # noqa: E402
from b1_diag import run  # noqa: E402
from common import TrainCfg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "edge_ml.csv")
OUT = os.path.join(ROOT, "results")

# 按威胁类别分组，对应 CIC 的 FAMILY 概念
b1_diag.FAMILY = {
    "DDoS_UDP": "DDoS", "DDoS_ICMP": "DDoS", "DDoS_HTTP": "DDoS", "DDoS_TCP": "DDoS",
    "SQL_injection": "Injection", "XSS": "Injection", "Uploading": "Injection",
    "Port_Scanning": "Recon", "Vulnerability_scanner": "Recon", "Fingerprinting": "Recon",
    "Password": "Credential", "MITM": "MITM", "Backdoor": "Malware", "Ransomware": "Malware",
}

DROP = {"frame.time", "ip.src_host", "ip.dst_host", "Attack_label"}
LABEL = "Attack_type"
BENIGN = "Normal"


def load_edge(max_per_class=15000, benign=24301, seed=0):
    df = pd.read_csv(DATA, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    lab = df[LABEL].astype(str).str.strip()
    rng = np.random.RandomState(seed)
    parts = []
    for lb, g in df.groupby(lab):
        n = benign if lb == BENIGN else max_per_class
        parts.append(g.iloc[rng.choice(len(g), min(n, len(g)), replace=False)])
    df = pd.concat(parts, ignore_index=True)
    lab = df[LABEL].astype(str).str.strip()

    y = (lab != BENIGN).to_numpy(np.int64)
    names = lab.to_numpy()
    names[names == BENIGN] = "BENIGN"   # b1_diag.run 硬编码了这个类名
    feats = [c for c in df.columns if c not in DROP and c != LABEL]
    X = df[feats].copy()
    for c in X.columns:
        if X[c].dtype == object:
            X[c] = pd.factorize(X[c])[0]
    x = X.apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"特征 {x.shape[1]} 维，样本 {x.shape[0]}", flush=True)
    print(pd.Series(names).value_counts().to_string(), flush=True)
    return x, y, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--holdouts", default="Ransomware,DDoS_UDP,MITM")
    ap.add_argument("--d-embed", type=int, default=32)
    ap.add_argument("--out", default="edge_diag.json")
    args = ap.parse_args()

    device = T.device("cuda" if T.cuda.is_available() else "cpu")
    cfg = TrainCfg(epochs=args.epochs, bs=256, lr=1e-3, wd=1e-4, warmup=10,
                   d_model=256, depth=2, d_embed=args.d_embed)
    x, y, names = load_edge()

    out_path = os.path.join(OUT, args.out)
    rows = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else []
    done = {(r["holdout"], r["seed"]) for r in rows}
    if done:
        print(f"续跑：已有 {len(done)} 组，跳过", flush=True)

    for h in [s.strip() for s in args.holdouts.split(",") if (names == s.strip()).any()]:
        for seed in range(args.seeds):
            if (h, seed) in done:
                continue
            r = run(x, y, names, h, cfg, device, seed=seed)
            r["seed"] = seed
            rows.append(r)
            os.makedirs(OUT, exist_ok=True)
            json.dump(rows, open(os.path.join(OUT, args.out), "w"), indent=1,
                      ensure_ascii=False)
            rho = r["zeroday_dist_q50"] / max(r["benign_dist_q50"], 1e-9)
            print(f"{h:22s} rho_d={rho:6.2f}  AUC(known|zd): paper={r['auc_s_paper']:.3f} "
                  f"dist={r['auc_s_dist']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df["rho_d"] = df["zeroday_dist_q50"] / df["benign_dist_q50"].clip(lower=1e-9)
    print("\n=== 汇总 ===")
    print(df[["holdout", "rho_d", "auc_s_paper", "auc_s_dist"]]
          .round(3).to_string(index=False))
    print(f"saved -> {os.path.join(OUT, args.out)}")


if __name__ == "__main__":
    main()
