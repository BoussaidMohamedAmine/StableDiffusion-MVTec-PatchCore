"""Vérifie les métriques par histogrammes contre des implémentations directes."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import label, gaussian_filter
from sklearn.metrics import roc_auc_score, auc
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import metrics as M

rng = np.random.default_rng(0)
N, S = 30, 64
gts = np.zeros((N, S, S), bool)
maps = gaussian_filter(rng.normal(size=(N, S, S)), (0, 2, 2))
for i in range(15):
    for _ in range(rng.integers(1, 3)):
        y, x, r = rng.integers(8, 56, 2).tolist() + [int(rng.integers(2, 7))]
        gts[i, y - r:y + r, x - r:x + r] = True
maps = maps + 0.8 * gaussian_filter(gts.astype(float), (0, 1.5, 1.5))

def aupro_ref(maps, gts, lim=0.3, steps=3000):
    ths = np.linspace(maps.max(), maps.min(), steps)
    comps = [(i, label(g)[0] == j) for i, g in enumerate(gts) for j in range(1, label(g)[1] + 1)]
    neg = ~gts
    fprs, pros = [], []
    for t in ths:
        b = maps >= t
        fprs.append((b & neg).sum() / neg.sum())
        pros.append(np.mean([(b[i] & c).sum() / c.sum() for i, c in comps]))
    fprs, pros = np.array(fprs), np.array(pros)
    k = fprs <= lim
    f, p = fprs[k], pros[k]
    p_lim = np.interp(lim, fprs, pros)
    return auc(np.append(f, lim), np.append(p, p_lim)) / lim

H = M.run_histograms(maps, gts)
labels = gts.reshape(N, -1).any(1).astype(int)
scores = maps.reshape(N, -1).max(1)
r = M.compute(scores, labels, H, np.ones(N, bool))
ref_pix = roc_auc_score(gts.ravel(), maps.ravel())
ref_pro = aupro_ref(maps, gts)
print(f"pixel AUROC  hist={r['auroc_pixel']:.5f}  sklearn={ref_pix:.5f}")
print(f"AUPRO        hist={r['aupro']:.5f}  direct ={ref_pro:.5f}")
assert abs(r["auroc_pixel"] - ref_pix) < 1e-3
assert abs(r["aupro"] - ref_pro) < 2e-3
print("OK")
