"""CLAD / MoVMF-CLAD 公共组件（忠实复现官方实现的距离定义）。

The official losses/clad_loss.py and util/distance.py use d = (1 - cos)/2 in [0,1];
this implementation follows the code.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch as T
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


# ---------------------------------------------------------------- model
class Encoder(nn.Module):
    """MLP: in -> d_model -> [d_model] * depth -> d_embed -> 单位球"""

    def __init__(self, d_in: int, d_model: int = 256, depth: int = 2,
                 d_embed: int = 64, dropout: float = 0.0):
        super().__init__()
        layers = [nn.Linear(d_in, d_model), nn.ReLU()]
        for _ in range(depth):
            layers += [nn.Linear(d_model, d_model), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(d_model, d_embed)

    def forward_features(self, x):
        return self.trunk(x)

    def forward(self, x):
        return F.normalize(self.head(self.trunk(x)), dim=-1)


# ---------------------------------------------------------------- losses
def _cossim_matrix(z: T.Tensor) -> T.Tensor:
    """与官方 util.distance.cossim 一致：d = (1 - cos) / 2"""
    zn = F.normalize(z, p=2, dim=-1)
    return (1.0 - zn @ zn.T) / 2.0


def _pair_loss(d, y, target_class, m=1.0, alpha=0.5, squared=True, eps=1e-8):
    """与官方 loss_calc / clad_calc 等价的「给定距离矩阵」版本。"""
    eq = (y.unsqueeze(0) == y.unsqueeze(1))
    anchor = (y == target_class).unsqueeze(1)
    sim_mask = eq & anchor
    dissim_mask = (~eq) & anchor

    sim_d = d * sim_mask
    dissim_d = T.where(dissim_mask, d, T.full_like(d, m))

    n_sim = (sim_d > eps).sum().float()
    if squared:
        sim_d = sim_d.pow(2)
    sim_loss = sim_d.sum() / (n_sim + eps)

    dissim_loss = F.relu(m - dissim_d)
    if squared:
        dissim_loss = dissim_loss.pow(2)
    n_dis = (dissim_loss > eps).sum().float()
    dissim_loss = dissim_loss.sum() / (n_dis + eps)
    return alpha * sim_loss + (1 - alpha) * dissim_loss


def clad_loss(z: T.Tensor, y: T.Tensor, m: float = 1.0, alpha: float = 0.5,
              squared: bool = True, eps: float = 1e-8) -> T.Tensor:
    """官方 CLADLoss 的等价实现。只在 y==0（良性）样本上做锚点。"""
    return _pair_loss(_cossim_matrix(z), y, 0, m, alpha, squared, eps)


def closr_loss(z: T.Tensor, y: T.Tensor, m: float = 1.0, alpha: float = 0.5,
               squared: bool = True, eps: float = 1e-8) -> T.Tensor:
    """官方 CLOSRLoss 的等价实现。z: [B, C, D]，每类一个子空间，全部类都做锚点。"""
    B, C, D = z.shape
    zt = F.normalize(z, p=2, dim=-1).transpose(0, 1)          # [C, B, D]
    sim = T.bmm(zt, zt.transpose(1, 2))                        # [C, B, B]
    d = (1 - sim) / 2
    return T.stack([_pair_loss(d[c], y, c, m, alpha, squared, eps)
                    for c in range(C)]).mean()


class CLOSRNet(nn.Module):
    """共享主干 + 每类一个线性投影头（官方 CLOSRMLP 的 linear 版本）。"""

    def __init__(self, d_in: int, n_classes: int, d_model: int = 256, depth: int = 2,
                 d_embed: int = 32, dropout: float = 0.0):
        super().__init__()
        layers = [nn.Linear(d_in, d_model), nn.ReLU()]
        for _ in range(depth):
            layers += [nn.Linear(d_model, d_model), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.trunk = nn.Sequential(*layers)
        self.n_classes = n_classes
        self.d_embed = d_embed
        self.head = nn.Linear(d_model, n_classes * d_embed)

    def forward_features(self, x):
        return self.trunk(x)

    def forward(self, x):
        f = self.trunk(x)
        z = self.head(f)
        return F.normalize(z.view(-1, self.n_classes, self.d_embed), dim=-1)


@T.no_grad()
def closr_embed(model: CLOSRNet, x: np.ndarray, device, bs: int = 4096) -> T.Tensor:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = T.as_tensor(x[i:i + bs], dtype=T.float32, device=device)
        out.append(model(xb))
    return T.cat(out)


@T.no_grad()
def closr_centroids(z: T.Tensor, y: T.Tensor, n_classes: int) -> T.Tensor:
    """每类在其自己子空间里的质心，C×D（官方 get_centroids）。"""
    cs = []
    for c in range(n_classes):
        ref = z[y == c, c, :]
        cs.append(F.normalize(ref.mean(dim=0, keepdim=True), dim=-1))
    return T.cat(cs, dim=0)


def closr_infer(z: T.Tensor, centroids: T.Tensor):
    """返回 (闭集概率 [N,C], OOD 分数 [N])。分数越大越异常。"""
    cos = (F.normalize(z, dim=-1) * centroids.unsqueeze(0)).sum(-1)   # [N, C]
    probs = T.softmax(cos, dim=1)
    osr = -(probs * cos.pow(2)).sum(1)
    return probs, osr


class MoVMFCLADLoss(nn.Module):
    """改进 A：良性建模为 K 分量 vMF。

    良性锚点只向最近的学到的质心收缩（正对），仍向 batch 内恶意样本推远（负对）。
    mu 为单位向量参数；额外加负载均衡项防止分量坍缩。
    """

    def __init__(self, n_comp: int, d_embed: int, m: float = 1.0, alpha: float = 0.5,
                 squared: bool = True, bal_w: float = 0.1, eps: float = 1e-8):
        super().__init__()
        self.n_comp = n_comp
        self.m = m
        self.alpha = alpha
        self.squared = squared
        self.bal_w = bal_w
        self.eps = eps
        mu = F.normalize(T.randn(n_comp, d_embed), dim=-1)
        self.mu = nn.Parameter(mu)
        self.register_buffer("assign_hist", T.zeros(n_comp))

    def forward(self, z: T.Tensor, y: T.Tensor):
        zn = F.normalize(z, p=2, dim=-1)
        mu = F.normalize(self.mu, p=2, dim=-1)
        cos_zk = zn @ mu.T                                  # [B,K]
        k_star = cos_zk.argmax(dim=1)                       # 最近分量

        benign = (y == 0)
        if benign.sum() < 2:
            return z.sum() * 0.0

        # 正对：良性锚点 -> 其最近质心
        cos_pos = cos_zk[benign, k_star[benign]]
        d_pos = (1.0 - cos_pos) / 2.0
        pos_loss = d_pos.pow(2) if self.squared else d_pos
        pos_loss = pos_loss.mean()

        # 负对：良性锚点 <-> batch 内恶意样本
        z_b = zn[benign]
        z_m = zn[~benign]
        if z_m.size(0) == 0:
            neg_loss = z.sum() * 0.0
        else:
            d_neg = (1.0 - z_b @ z_m.T) / 2.0
            neg = F.relu(self.m - d_neg)
            if self.squared:
                neg = neg.pow(2)
            neg_loss = neg.mean()

        # 负载均衡：分量使用率与均匀分布的平方偏差
        with T.no_grad():
            p = T.bincount(k_star[benign], minlength=self.n_comp).float()
            p = p / p.sum().clamp_min(1)
        bal = ((p - 1.0 / self.n_comp) ** 2).sum()

        return self.alpha * pos_loss + (1 - self.alpha) * neg_loss + self.bal_w * bal


# ---------------------------------------------------------------- inference
@T.no_grad()
def embed(model: nn.Module, x: np.ndarray, device, bs: int = 4096) -> T.Tensor:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xb = T.as_tensor(x[i:i + bs], dtype=T.float32, device=device)
        out.append(model(xb))
    return T.cat(out)


def data_centroid(z: T.Tensor) -> T.Tensor:
    """良性质心 = 归一化的良性嵌入均值"""
    return F.normalize(z.mean(dim=0, keepdim=True), dim=-1)


def score_single(z: T.Tensor, mu: T.Tensor) -> np.ndarray:
    """s(x) = -(z·mu)，越高越异常"""
    return (-(F.normalize(z, dim=-1) @ mu.T)).squeeze(-1).cpu().numpy()


def score_mixture(z: T.Tensor, mu: T.Tensor, pi: T.Tensor, kappa: float = 10.0) -> np.ndarray:
    """改进 A：s(x) = -logsumexp_k(log pi_k + kappa * cos(z, mu_k))"""
    cos = F.normalize(z, dim=-1) @ F.normalize(mu, dim=-1).T
    logits = T.log(pi.clamp_min(1e-8)).unsqueeze(0) + kappa * cos
    return (-T.logsumexp(logits, dim=1)).cpu().numpy()


# ---------------------------------------------------------------- metrics
def fpr_at_tpr(y_true: np.ndarray, score: np.ndarray, tpr: float = 0.95) -> float:
    """给定目标 TPR，返回对应 FPR（score 越大越异常）。"""
    from sklearn.metrics import roc_curve
    fpr, tpr_arr, _ = roc_curve(y_true, score)
    idx = np.searchsorted(tpr_arr, tpr)
    idx = min(idx, len(fpr) - 1)
    return float(fpr[idx])


def tpr_at_fpr(y_true: np.ndarray, score: np.ndarray, fpr_target: float = 0.01) -> float:
    from sklearn.metrics import roc_curve
    fpr, tpr_arr, _ = roc_curve(y_true, score)
    idx = np.searchsorted(fpr, fpr_target)
    idx = min(idx, len(tpr_arr) - 1)
    return float(tpr_arr[idx])


def summarize(y_true: np.ndarray, score: np.ndarray) -> dict:
    return {
        "auroc": float(roc_auc_score(y_true, score)),
        "fpr@95": fpr_at_tpr(y_true, score, 0.95),
        "fpr@99": fpr_at_tpr(y_true, score, 0.99),
        "tpr@1%": tpr_at_fpr(y_true, score, 0.01),
    }


# ---------------------------------------------------------------- training
@dataclass
class TrainCfg:
    epochs: int = 200
    bs: int = 256
    lr: float = 1e-3
    wd: float = 1e-4
    warmup: int = 20
    d_model: int = 256
    depth: int = 2
    d_embed: int = 64
    dropout: float = 0.0
    seed: int = 0
    log_every: int = 0
    extra: dict = field(default_factory=dict)


def cosine_warmup(step, total, warmup, base_lr):
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1 + np.cos(np.pi * prog))


def train(model: nn.Module, criterion, x_tr, y_tr, cfg: TrainCfg, device,
          balanced: bool = True, seed: Optional[int] = None) -> nn.Module:
    """均衡采样（官方做法：WeightedRandomSampler 逆频率加权）。"""
    seed = cfg.seed if seed is None else seed
    g = T.Generator().manual_seed(seed)
    T.manual_seed(seed)

    x_tr = T.as_tensor(x_tr, dtype=T.float32)
    y_tr = T.as_tensor(y_tr, dtype=T.int64)
    n = len(x_tr)

    if balanced:
        # 与官方 data/loaders.py 一致：逆频率加权，且 count==1 的类权重置 0
        cnt = T.bincount(y_tr).float().clamp_min(1)
        w = 1.0 / cnt
        w[w == 1] = 0.0
        samples_weight = w[y_tr]
        sampler = T.utils.data.WeightedRandomSampler(
            samples_weight.double(), num_samples=n, replacement=True, generator=g)
    else:
        sampler = T.utils.data.RandomSampler(range(n), generator=g)

    dl = T.utils.data.DataLoader(
        T.utils.data.TensorDataset(x_tr, y_tr), batch_size=cfg.bs,
        sampler=sampler, drop_last=True, num_workers=0)

    opt = T.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    total = cfg.epochs * max(len(dl), 1)
    step = 0
    model.train()
    for ep in range(cfg.epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            for gp in opt.param_groups:
                gp["lr"] = cosine_warmup(step, total, cfg.warmup, cfg.lr)
            opt.zero_grad(set_to_none=True)
            z = model(xb)
            loss = criterion(z, yb)
            loss.backward()
            opt.step()
            step += 1
        if cfg.log_every and (ep + 1) % cfg.log_every == 0:
            print(f"    ep{ep+1:3d} loss={loss.item():.4f}", flush=True)
    return model
