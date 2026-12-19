"""Évaluation générative : fidélité, couverture, risque de duplication.

Toutes les mesures portent sur des DÉCOUPES centrées sur le défaut (boîte du
masque, côté >= 64 px à 256 px), et non sur l'image entière : une mesure
globale est dominée par l'objet et ne voit pas le défaut (limite de la v3).

Ensembles comparés (par catégorie et par graine) :
  reel_K      : les K défauts réels étiquetés (les « cas déjà présents »)
  reel_ref    : défauts réels tenus à l'écart (galerie de mesure uniquement,
                jamais utilisée pour entraîner ni pour choisir quoi que ce soit)
  synth       : 120 défauts par diffusion (R3)
  aug         : 120 copies augmentées (R2) -> TÉMOIN POSITIF de duplication
  temoin      : inpainting « surface intacte » (artefacts sans défaut)

Quasi-duplication : distance cosinus DINOv2 au plus proche défaut de reel_K.
Seuil tau = 5e centile des distances reel_ref -> reel_K (calibration réel->réel).
Critère relatif complémentaire (Gu et al.) : d1/d2 < 1/3.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from scipy import linalg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import (CACHE, CFG, RESULTS, SYNTH, eval_samples, load_mask, load_rgb,  # noqa: E402
                        real_train_samples, synth_samples)
from src.run_detection import make_augmented  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def crop(sample, out: int) -> Image.Image:
    img = load_rgb(sample.path)
    m = load_mask(sample.mask_path)
    ys, xs = np.where(m)
    if len(ys) == 0:
        cy = cx = 128
        side = 64
    else:
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        side = max(64, 1.5 * max(ys.max() - ys.min(), xs.max() - xs.min()))
    side = min(side, 256)
    x0 = int(np.clip(cx - side / 2, 0, 256 - side))
    y0 = int(np.clip(cy - side / 2, 0, 256 - side))
    return img.crop((x0, y0, x0 + int(side), y0 + int(side))).resize((out, out), Image.Resampling.BICUBIC)


class Embedders:
    def __init__(self):
        from transformers import AutoModel
        self.dino = AutoModel.from_pretrained("facebook/dinov2-small").to(DEV).eval()
        inc = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1)
        inc.fc = torch.nn.Identity()
        self.inc = inc.to(DEV).eval()
        self.tf = lambda s: torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(), torchvision.transforms.Normalize(MEAN, STD)])

    @torch.no_grad()
    def embed(self, samples) -> tuple[np.ndarray, np.ndarray]:
        tf = self.tf(None)
        d, i = [], []
        for k in range(0, len(samples), 32):
            chunk = samples[k:k + 32]
            xd = torch.stack([tf(crop(s, 224)) for s in chunk]).to(DEV)
            xi = torch.stack([tf(crop(s, 299)) for s in chunk]).to(DEV)
            cls = self.dino(pixel_values=xd).last_hidden_state[:, 0]
            d.append(torch.nn.functional.normalize(cls, dim=1).cpu().numpy())
            i.append(self.inc(xi).cpu().numpy())
        return np.concatenate(d), np.concatenate(i)


# --------------------------------------------------------------------------
def cosdist(a, b):
    return 1 - a @ b.T


def fid(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    c1, c2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cm, _ = linalg.sqrtm(c1 @ c2, disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(c1 + c2 - 2 * cm.real))


def kid(a, b, n_sub=100, seed=0):
    rng = np.random.default_rng(seed)
    d = a.shape[1]
    m = min(len(a), len(b), 50)
    k = lambda x, y: (x @ y.T / d + 1) ** 3
    vals = []
    for _ in range(n_sub):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1))
                    + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals))


def density_coverage(real, fake, k=5):
    """Naeem et al. (2020), en distance cosinus."""
    drr = cosdist(real, real)
    np.fill_diagonal(drr, np.inf)
    radius = np.sort(drr, 1)[:, k - 1]
    drf = cosdist(real, fake)
    density = float((drf < radius[:, None]).sum() / (k * len(fake)))
    coverage = float((drf.min(1) < radius).mean())
    return density, coverage


def main():
    emb = Embedders()
    rows, per_img = [], []
    for cat in CFG["data"]["categories"]:
        ev = [s for s in eval_samples(cat) if s.label == 1]
        rk = real_train_samples(cat)
        e_ref_d, e_ref_i = emb.embed(ev)
        e_k_d, e_k_i = emb.embed(rk)
        rare = np.array([s.group == "rare" for s in ev])
        # Calibration réel -> réel
        d_rr = cosdist(e_ref_d, e_k_d).min(1)
        tau = float(np.percentile(d_rr, 5))
        sets = {"reel_K": (rk, e_k_d, e_k_i)}
        for seed in CFG["seeds"]:
            if not (SYNTH / "defaut" / f"seed{seed}" / cat / "meta.json").exists():
                continue
            ss = synth_samples(cat, seed, "defaut")
            sets[f"synth_{seed}"] = (ss, *emb.embed(ss))
            aa = make_augmented(cat, seed)
            sets[f"aug_{seed}"] = (aa, *emb.embed(aa))
            if (SYNTH / "temoin" / f"seed{seed}" / cat / "meta.json").exists():
                tt = synth_samples(cat, seed, "temoin")
                sets[f"temoin_{seed}"] = (tt, *emb.embed(tt))
        for name, (smp, ed, ei) in sets.items():
            kind, _, seed = name.partition("_")
            if name == "reel_K":
                kind, seed = "reel_K", ""
            dk = cosdist(ed, e_k_d)
            srt = np.sort(dk, 1)
            d1 = srt[:, 0] if kind != "reel_K" else np.sort(dk, 1)[:, 1]
            d2 = srt[:, 1] if kind != "reel_K" else srt[:, 2]
            dens, cov = density_coverage(e_ref_d, ed)
            _, cov_rare = density_coverage(e_ref_d[rare], ed) if rare.sum() > 5 else (np.nan, np.nan)
            rows.append({
                "categorie": cat, "ensemble": kind, "seed": seed, "n": len(smp),
                "kid_x1000": 1000 * kid(e_ref_i, ei), "fid_indicatif": fid(e_ref_i, ei),
                "density": dens, "coverage": cov, "coverage_rare": cov_rare,
                "d1_median": float(np.median(d1)), "tau": tau,
                "taux_quasi_dup_tau": float((d1 < tau).mean()),
                "taux_ratio_gu": float((d1 / np.maximum(d2, 1e-9) < 1 / 3).mean()),
            })
            if kind == "synth":
                flagged = [Path(s.path).name for s, a, b in zip(smp, d1, d2) if a < tau or a / max(b, 1e-9) < 1 / 3]
                f = RESULTS / "dup_flags" / f"{cat}_seed{seed}.json"
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"tau": tau, "flagged": flagged}, indent=1), encoding="utf-8")
                for s, a in zip(smp, d1):
                    per_img.append({"categorie": cat, "seed": seed, "image": Path(s.path).name,
                                    "defaut": s.dtype, "d1": float(a), "tau": tau,
                                    "surface_pct": s.meta.get("surface_pct"),
                                    "ecart_moyen_masque": s.meta.get("ecart_moyen_masque")})
        # distribution réel->réel (référence pour la figure)
        for v in d_rr:
            per_img.append({"categorie": cat, "seed": "", "image": "reel_ref", "defaut": "reel",
                            "d1": float(v), "tau": tau})
        print(pd.DataFrame([r for r in rows if r["categorie"] == cat]).round(4).to_string(index=False))
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "generative_metrics.csv", index=False)
    pd.DataFrame(per_img).to_csv(RESULTS / "distances_plus_proche_voisin.csv", index=False)


if __name__ == "__main__":
    main()
