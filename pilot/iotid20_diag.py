"""在 IoTID20（真实 IoT 流量）上复现 r–AUC 诊断，作为第二个数据集。"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b1_diag import run  # noqa: E402
from common import TrainCfg  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "iotid20.csv")
OUT = os.path.join(ROOT, "results")


def load(benign=30000, per_class=15000, seed=0):
    df = pd.read_csv(DATA)
    df["Label"] = df["Label"].replace({"Normal": "BENIGN"})
    rng = np.random.RandomState(seed)
    parts = []
    for lb, g in df.groupby("Label"):
        n = benign if lb == "BENIGN" else per_class
        parts.append(g.iloc[rng.choice(len(g), min(n, len(g)), replace=False)])
    df = pd.concat(parts, ignore_index=True)
    names = df["Label"].to_numpy()
    x = df.drop(columns=["Label"]).to_numpy(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    device = T.device("cuda" if T.cuda.is_available() else "cpu")
    cfg = TrainCfg(epochs=args.epochs, bs=256, lr=1e-3, wd=1e-4, warmup=10,
                   d_model=256, depth=2, d_embed=32)
    x, names = load()
    classes = sorted(set(names) - {"BENIGN"})
    print(f"样本 {x.shape}；零日候选 {len(classes)} 类：{classes}", flush=True)

    rows = []
    for h in classes:
        for seed in range(args.seeds):
            r = run(x, np.zeros(len(x), dtype=np.int64), names, h, cfg, device, seed=seed)
            r["seed"] = seed
            rows.append(r)
            ratio = max(r["zeroday_dist_q50"], 1e-6) / max(r["benign_dist_q50"], 1e-6)
            print(f"  {h:24s} r={ratio:7.2f} softmax={r['auc_s_paper']:.3f} "
                  f"距离={r['auc_s_dist']:.3f} 壳层={r['auc_s_shell']:.3f}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "iotid20_diag.json")
    json.dump(rows, open(p, "w"), indent=1, ensure_ascii=False)
    print(f"saved -> {p}", flush=True)


if __name__ == "__main__":
    main()
