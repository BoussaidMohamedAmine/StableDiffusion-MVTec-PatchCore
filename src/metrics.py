"""Métriques de détection : AUROC image, AUROC pixel, AUPRO (FPR <= 0,3).

AUROC pixel et AUPRO sont calculés à partir d'histogrammes par image
(B = 2000 classes de score). Cela rend le bootstrap apparié sur les images
de test quasi gratuit : rééchantillonner des images = pondérer des histogrammes.
L'erreur de discrétisation est < 1e-3 (vérifiée contre sklearn dans les tests).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label as cc_label
from sklearn.metrics import roc_auc_score

N_BINS = 2000
FPR_LIMIT = 0.3


def run_histograms(maps: np.ndarray, gts: np.ndarray) -> dict:
    """maps, gts : N x H x W. Retourne les histogrammes nécessaires aux métriques."""
    lo, hi = float(maps.min()), float(maps.max())
    edges = np.linspace(lo, hi + 1e-9, N_BINS + 1)
    N = len(maps)
    hn = np.zeros((N, N_BINS), np.float64)
    ha = np.zeros((N, N_BINS), np.float64)
    comps, owner = [], []
    for i in range(N):
        b = np.clip(np.searchsorted(edges, maps[i].ravel(), side="right") - 1, 0, N_BINS - 1)
        g = gts[i].ravel().astype(bool)
        hn[i] = np.bincount(b[~g], minlength=N_BINS)
        ha[i] = np.bincount(b[g], minlength=N_BINS)
        if g.any():
            lab, n = cc_label(gts[i])
            lab = lab.ravel()
            for j in range(1, n + 1):
                comps.append(np.bincount(b[lab == j], minlength=N_BINS))
                owner.append(i)
    hc = np.array(comps, np.float64) if comps else np.zeros((0, N_BINS))
    return {"hn": hn, "ha": ha, "hc": hc, "owner": np.array(owner, int)}


def _tail(h: np.ndarray) -> np.ndarray:
    """Effectif au-dessus de chaque seuil (seuils décroissants), préfixé de 0."""
    c = np.cumsum(h[..., ::-1], axis=-1)
    return np.concatenate([np.zeros(h.shape[:-1] + (1,)), c], axis=-1)


def pixel_auroc(hn: np.ndarray, ha: np.ndarray) -> float:
    if ha.sum() == 0 or hn.sum() == 0:
        return float("nan")
    fpr = _tail(hn) / hn.sum()
    tpr = _tail(ha) / ha.sum()
    return float(np.trapezoid(tpr, fpr))


def aupro(hn: np.ndarray, hc: np.ndarray, wc: np.ndarray | None = None) -> float:
    if len(hc) == 0:
        return float("nan")
    wc = np.ones(len(hc)) if wc is None else wc
    if wc.sum() == 0:
        return float("nan")
    fpr = _tail(hn) / hn.sum()
    per = _tail(hc) / hc.sum(1, keepdims=True)
    pro = (wc[:, None] * per).sum(0) / wc.sum()
    keep = fpr <= FPR_LIMIT
    f, p = fpr[keep], pro[keep]
    # interpolation au point FPR = 0,3
    k = int(keep.sum())
    if k < len(fpr):
        f1, f2, p1, p2 = fpr[k - 1], fpr[k], pro[k - 1], pro[k]
        pk = p1 + (p2 - p1) * (FPR_LIMIT - f1) / max(f2 - f1, 1e-12)
        f, p = np.append(f, FPR_LIMIT), np.append(p, pk)
    return float(np.trapezoid(p, f) / FPR_LIMIT)


def compute(scores: np.ndarray, labels: np.ndarray, H: dict, sel: np.ndarray,
            w: np.ndarray | None = None) -> dict:
    """Métriques sur le sous-ensemble booléen `sel`, poids d'images optionnels `w`."""
    w = np.ones(len(scores)) if w is None else w.astype(float)
    ws = w * sel
    out = {}
    y, s = labels[ws > 0], scores[ws > 0]
    out["auroc_image"] = (float(roc_auc_score(y, s, sample_weight=ws[ws > 0]))
                          if len(np.unique(y)) == 2 else float("nan"))
    hn = (ws[:, None] * H["hn"]).sum(0)
    ha = (ws[:, None] * H["ha"]).sum(0)
    out["auroc_pixel"] = pixel_auroc(hn, ha)
    wc = ws[H["owner"]] if len(H["owner"]) else np.zeros(0)
    out["aupro"] = aupro(hn, H["hc"], wc)
    return out


def bootstrap_weights(n: int, B: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(float)
