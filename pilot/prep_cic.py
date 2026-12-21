"""本地预处理 CIC-IDS2017：清洗 + 分层抽样，产出一个可上传的小文件。

CIC-IDS2017 的原始 CSV 有几处坑：列名带前导空格、`Flow Bytes/s` 有 inf、
存在大量重复行、Web Attack 的 '�' 编码字符。这里统一处理。
"""

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "cicids")
DST = os.path.join(ROOT, "data", "cic_sub.csv.gz")

BENIGN_N = 60000
ATK_N = 20000


def norm_label(s: str) -> str:
    s = str(s).strip().replace("\ufffd", "-")
    for a, b in (("Web Attack - Brute Force", "Web-BruteForce"),
                 ("Web Attack - XSS", "Web-XSS"),
                 ("Web Attack - Sql Injection", "Web-SQLi"),
                 ("DoS Hulk", "DoS-Hulk"),
                 ("DoS GoldenEye", "DoS-GoldenEye"),
                 ("DoS slowloris", "DoS-slowloris"),
                 ("DoS Slowhttptest", "DoS-Slowhttptest"),
                 ("FTP-Patator", "FTP-Patator"),
                 ("SSH-Patator", "SSH-Patator")):
        if s.startswith(a.split(" - ")[0]) and a.split(" - ")[-1].lower() in s.lower():
            return b
    return s


def main():
    files = sorted(glob.glob(os.path.join(SRC, "*.csv")))
    print(f"{len(files)} 个 CSV")
    frames = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        df.columns = [c.strip() for c in df.columns]
        lab = [c for c in df.columns if c.lower() == "label"][0]
        df[lab] = df[lab].map(norm_label)
        num = df.drop(columns=[lab]).apply(pd.to_numeric, errors="coerce")
        num = num.replace([np.inf, -np.inf], np.nan)
        df = pd.concat([num, df[[lab]]], axis=1).dropna()
        print(f"  {os.path.basename(f)[:45]:45s} {df.shape[0]:7d} 行  {df[lab].nunique()} 类")
        frames.append(df)

    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    print(f"\n合并去重后 {df.shape[0]} 行")

    rng = np.random.RandomState(0)
    parts = []
    for lb, g in df.groupby(df.columns[-1]):
        n = BENIGN_N if lb == "BENIGN" else ATK_N
        parts.append(g.iloc[rng.choice(len(g), min(n, len(g)), replace=False)])
    out = pd.concat(parts, ignore_index=True)
    print(f"抽样后 {out.shape[0]} 行，{out.shape[1]-1} 特征")
    print(out.iloc[:, -1].value_counts().to_string())

    out.to_csv(DST, index=False, compression="gzip")
    print(f"\nsaved -> {DST}  ({os.path.getsize(DST)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
