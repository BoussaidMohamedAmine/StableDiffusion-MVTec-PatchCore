"""Détecteur : PatchCore (non supervisé) + tête logistique supervisée, fusion z-score.

- Backbone : WideResNet50-2 ImageNet gelé, layer2 + layer3 (comme PatchCore).
- Features de patch 1024-d sur une grille 32x32 (entrée 256x256).
- PatchCore : coreset glouton 10 % (projection aléatoire 128-d), score = distance
  au plus proche voisin de la banque mémoire.
- Tête : régression logistique sur les features de patch ; positifs = patchs
  couverts à >= 25 % par un masque de défaut ; négatifs = patchs normaux.
- Fusion : z(PatchCore) + z(tête), normalisation estimée sur train/good tenu
  à l'écart (jamais sur le test).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from scipy.ndimage import gaussian_filter

from src.common import CACHE, CFG, SIZE, load_mask, load_rgb

D = CFG["detector"]
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
GRID = SIZE // 8   # 32


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        m = torchvision.models.wide_resnet50_2(
            weights=torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
        self.stem = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
        self.l2, self.l3 = m.layer2, m.layer3
        self.eval()

    @torch.no_grad()
    def forward(self, x):
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        f2 = self.l2(self.stem(x))
        f3 = self.l3(f2)
        p = lambda f: F.avg_pool2d(f, 3, 1, 1)           # agrégation locale 3x3
        f3 = F.interpolate(p(f3), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([p(f2), f3], 1)                    # B x 1536 x 32 x 32
        B, C, H, W = f.shape
        f = f.permute(0, 2, 3, 1).reshape(-1, 1, C)
        f = F.adaptive_avg_pool1d(f, D["feature_dim"])   # réduction 1536 -> 1024
        return f.reshape(B, H, W, -1)


_BB = None


def backbone():
    global _BB
    if _BB is None:
        _BB = Backbone().to(DEV)
    return _BB


def _to_tensor(paths):
    arr = np.stack([np.asarray(load_rgb(p), dtype=np.float32) / 255 for p in paths])
    return torch.from_numpy(arr).permute(0, 3, 1, 2)


def features(paths: list[str], batch: int = 16, cache: bool = True) -> torch.Tensor:
    """Retourne N x 32 x 32 x 1024 (float16, CPU). Mise en cache disque."""
    key = hashlib.md5("|".join(map(str, paths)).encode()).hexdigest()[:16]
    f = CACHE / "features" / f"{key}.pt"
    if cache and f.exists():
        return torch.load(f)
    out = []
    for i in range(0, len(paths), batch):
        x = _to_tensor(paths[i:i + batch]).to(DEV)
        out.append(backbone()(x).half().cpu())
    t = torch.cat(out)
    if cache:
        f.parent.mkdir(parents=True, exist_ok=True)
        torch.save(t, f)
    return t


def patch_mask(mask_paths: list[str | None]) -> torch.Tensor:
    """Fraction de chaque patch (8x8 px) couverte par le masque : N x 32 x 32."""
    m = np.stack([load_mask(p).astype(np.float32) for p in mask_paths])
    return F.avg_pool2d(torch.from_numpy(m)[:, None], 8)[:, 0]


# --------------------------------------------------------------------------
# PatchCore
# --------------------------------------------------------------------------
def greedy_coreset(x: torch.Tensor, ratio: float, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    proj = torch.randn(x.shape[1], D["projection_dim"], generator=g).to(DEV) / D["projection_dim"] ** 0.5
    z = (x.to(DEV).float() @ proj)
    n = max(1, int(len(z) * ratio))
    sel = [int(torch.randint(len(z), (1,), generator=g))]
    mind = torch.cdist(z, z[sel[-1]][None])[:, 0]
    for _ in range(n - 1):
        i = int(torch.argmax(mind))
        sel.append(i)
        mind = torch.minimum(mind, torch.cdist(z, z[i][None])[:, 0])
    return torch.tensor(sel)


class PatchCore:
    def __init__(self, train_feats: torch.Tensor, seed: int):
        flat = train_feats.reshape(-1, train_feats.shape[-1])
        idx = greedy_coreset(flat, D["coreset_ratio"], seed)
        self.bank = flat[idx].to(DEV).float()

    @torch.no_grad()
    def score(self, feats: torch.Tensor) -> np.ndarray:
        N, H, W, C = feats.shape
        out = []
        for i in range(N):
            q = feats[i].reshape(-1, C).to(DEV).float()
            d = torch.cdist(q, self.bank).min(1).values
            out.append(d.reshape(H, W).cpu().numpy())
        return np.stack(out)


# --------------------------------------------------------------------------
# Tête logistique supervisée
# --------------------------------------------------------------------------
class LogisticHead:
    def __init__(self, pos: torch.Tensor, neg: torch.Tensor, seed: int, epochs: int = 300):
        torch.manual_seed(seed)
        X = torch.cat([pos, neg]).to(DEV).float()
        y = torch.cat([torch.ones(len(pos)), torch.zeros(len(neg))]).to(DEV)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        w = torch.where(y == 1, 0.5 / len(pos), 0.5 / len(neg))
        self.lin = torch.nn.Linear(X.shape[1], 1).to(DEV)
        opt = torch.optim.Adam(self.lin.parameters(), lr=1e-2, weight_decay=0)
        for _ in range(epochs):
            opt.zero_grad()
            logit = self.lin(X)[:, 0]
            loss = (w * F.binary_cross_entropy_with_logits(logit, y, reduction="none")).sum()
            loss = loss + 1e-3 * (self.lin.weight ** 2).sum()
            loss.backward()
            opt.step()

    @torch.no_grad()
    def score(self, feats: torch.Tensor) -> np.ndarray:
        N, H, W, C = feats.shape
        out = []
        for i in range(N):
            q = (feats[i].reshape(-1, C).to(DEV).float() - self.mu) / self.sd
            out.append(self.lin(q)[:, 0].reshape(H, W).cpu().numpy())
        return np.stack(out)


def build_head_data(defect_feats, defect_pmask, normal_feats, seed):
    """Positifs : patchs de défaut ; négatifs : patchs normaux + fond des images défectueuses."""
    rng = np.random.default_rng(seed)
    thr = D["positive_patch_min_mask_fraction"]
    C = defect_feats.shape[-1]
    df = defect_feats.reshape(-1, C)
    pm = defect_pmask.reshape(-1)
    pos = df[pm >= thr]
    bg = df[pm == 0]
    nf = normal_feats.reshape(-1, C)
    n_neg = min(D["n_negative_normal_patches"], len(nf))
    neg = nf[torch.from_numpy(rng.choice(len(nf), n_neg, replace=False))]
    n_bg = min(len(bg), n_neg // 3)
    if n_bg > 0:
        neg = torch.cat([neg, bg[torch.from_numpy(rng.choice(len(bg), n_bg, replace=False))]])
    return pos, neg


# --------------------------------------------------------------------------
def upsample_smooth(maps: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(maps)[:, None].float()
    up = F.interpolate(t, size=(SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0].numpy()
    s = D["smoothing_sigma"]
    return np.stack([gaussian_filter(m, sigma=s) for m in up])


def znorm_params(val_maps: np.ndarray) -> tuple[float, float]:
    return float(val_maps.mean()), float(val_maps.std() + 1e-8)
