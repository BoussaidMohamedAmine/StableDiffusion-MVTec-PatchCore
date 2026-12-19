"""Expérience principale : régimes R1/R2/R3 + ablations, 3 graines x 3 catégories.

Sorties :
  results/runs.csv                      une ligne par (catégorie, config, graine, sous-ensemble)
  results/raw/<cat>_<config>_<seed>.npz scores image, histogrammes (bootstrap), seuil val
  results/predictions/<cat>_<config>_<seed>.csv  scores par image de test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter
import torchvision.transforms.v2.functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import (CACHE, CFG, RESULTS, SYNTH, Sample, eval_samples, get_splits,  # noqa: E402
                        load_mask, real_train_samples, set_seed, synth_samples)
from src import detector as det  # noqa: E402
from src import metrics as M  # noqa: E402

A = CFG["augmentation_R2"]


# --------------------------------------------------------------------------
# R2 : augmentation classique des K défauts réels (image + masque conjointement)
# --------------------------------------------------------------------------
def make_augmented(cat: str, seed: int) -> list[Sample]:
    out = CACHE / "aug" / f"seed{seed}" / cat
    meta_f = out / "meta.json"
    reals = real_train_samples(cat)
    if not meta_f.exists():
        (out / "masks").mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(seed * 7 + 1)
        meta = []
        for n in range(A["n_total"]):
            s = reals[n % len(reals)]
            img = Image.open(s.path).convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            msk = Image.fromarray((load_mask(s.mask_path) * 255).astype(np.uint8))
            fill = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(0))
            ang = float(rng.uniform(-A["rotation_deg"], A["rotation_deg"]))
            tr = [int(rng.integers(-A["translate_px"], A["translate_px"] + 1)) for _ in range(2)]
            sc = float(rng.uniform(*A["scale"]))
            img = TF.affine(img, angle=ang, translate=tr, scale=sc, shear=[0.0], fill=list(fill))
            msk = TF.affine(msk, angle=ang, translate=tr, scale=sc, shear=[0.0], fill=0,
                            interpolation=TF.InterpolationMode.NEAREST)
            img = ImageEnhance.Brightness(img).enhance(1 + rng.uniform(-A["brightness"], A["brightness"]))
            img = ImageEnhance.Contrast(img).enhance(1 + rng.uniform(-A["contrast"], A["contrast"]))
            if rng.random() < A["blur_p"]:
                img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5, 1.5))))
            img.save(out / f"aug_{n:03d}.png")
            msk.save(out / "masks" / f"aug_{n:03d}_mask.png")
            meta.append({"image": f"aug_{n:03d}.png", "mask": f"masks/aug_{n:03d}_mask.png",
                         "defaut": s.dtype, "source": Path(s.path).name})
        meta_f.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    meta = json.loads(meta_f.read_text(encoding="utf-8"))
    return [Sample(str(out / m["image"]), 1, m["defaut"], str(out / m["mask"]), "aug", m) for m in meta]


def dedup_filter(cat: str, seed: int, synth: list[Sample]) -> list[Sample] | None:
    f = RESULTS / "dup_flags" / f"{cat}_seed{seed}.json"
    if not f.exists():
        return None
    flagged = set(json.loads(f.read_text(encoding="utf-8"))["flagged"])
    return [s for s in synth if Path(s.path).name not in flagged]


# --------------------------------------------------------------------------
def configs_for(cat: str, seed: int) -> dict[str, list[Sample]]:
    real = real_train_samples(cat)
    synth = synth_samples(cat, seed, "defaut")
    cfgs = {
        "R1_reel": real,
        "R2_aug_classique": real + make_augmented(cat, seed),
        "R3_synthetique": real + synth,
        "abl_synthetique_seul": synth,
        "abl_dose_30": real + synth[:30],
        "abl_dose_60": real + synth[:60],
    }
    temoin_dir = SYNTH / "temoin" / f"seed{seed}" / cat / "meta.json"
    if temoin_dir.exists():
        cfgs["abl_temoin_inpainting"] = real + synth_samples(cat, seed, "temoin")
    dd = dedup_filter(cat, seed, synth)
    if dd is not None:
        cfgs["abl_sans_quasi_dupliques"] = real + dd
    # ANALYSE EXPLORATOIRE POST HOC (non pré-enregistrée, ajoutée après inspection
    # visuelle des synthétiques, AVANT tout résultat complet) : ne garder que les
    # synthétiques dont l'écart moyen dans le masque est >= 10 niveaux de gris.
    visibles = [s for s in synth if s.meta.get("ecart_moyen_masque", 0) >= 10]
    if visibles:
        cfgs["posthoc_synth_visibles"] = real + visibles
    return cfgs


def evaluate(cat, config, seed, maps, val_maps, ev, rows):
    gts = np.stack([load_mask(s.mask_path) for s in ev])
    labels = np.array([s.label for s in ev])
    groups = np.array([s.group for s in ev])
    scores = maps.reshape(len(maps), -1).max(1)
    val_scores = val_maps.reshape(len(val_maps), -1).max(1)
    H = M.run_histograms(maps, gts)
    subsets = {"all": np.ones(len(ev), bool),
               "known": np.isin(groups, ["good", "known"]),
               "rare": np.isin(groups, ["good", "rare"])}
    for name, sel in subsets.items():
        r = M.compute(scores, labels, H, sel)
        rows.append({"categorie": cat, "config": config, "seed": seed, "subset": name, **r})
    thr = float(np.percentile(val_scores, 99))
    raw = RESULTS / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(raw / f"{cat}_{config}_{seed}.npz", scores=scores, labels=labels,
                        groups=groups, hn=H["hn"].astype(np.float32), ha=H["ha"].astype(np.float32),
                        hc=H["hc"].astype(np.float32), owner=H["owner"], threshold=thr)
    pred = RESULTS / "predictions"
    pred.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"image": [s.path for s in ev], "type": [s.dtype for s in ev], "groupe": groups,
                  "label": labels, "score": scores, "detecte": scores > thr,
                  "surface_gt_pct": gts.reshape(len(gts), -1).mean(1) * 100}
                 ).to_csv(pred / f"{cat}_{config}_{seed}.csv", index=False)


def run_category(cat: str, seeds: list[int], rows: list) -> None:
    sp = get_splits()[cat]
    ev = eval_samples(cat)
    t0 = time.time()
    f_train = det.features(sp["train_normal"])
    f_val = det.features(sp["val_normal"])
    f_eval = det.features([s.path for s in ev])
    print(f"[{cat}] features en {time.time() - t0:.0f}s ; train={tuple(f_train.shape)}")
    for seed in seeds:
        set_seed(seed)
        t1 = time.time()
        pc = det.PatchCore(f_train, seed)
        pc_eval = det.upsample_smooth(pc.score(f_eval))
        pc_val = det.upsample_smooth(pc.score(f_val))
        mu, sd = det.znorm_params(pc_val)
        z_eval, z_val = (pc_eval - mu) / sd, (pc_val - mu) / sd
        evaluate(cat, "abl_patchcore_seul", seed, z_eval, z_val, ev, rows)
        print(f"  seed={seed} PatchCore {time.time() - t1:.0f}s (banque={len(pc.bank)})")
        del pc
        torch.cuda.empty_cache()
        for config, pos in configs_for(cat, seed).items():
            set_seed(seed)
            f_pos = det.features([s.path for s in pos])
            pm = det.patch_mask([s.mask_path for s in pos])
            P, Nn = det.build_head_data(f_pos, pm, f_train, seed)
            head = det.LogisticHead(P, Nn, seed)
            h_eval = det.upsample_smooth(head.score(f_eval))
            h_val = det.upsample_smooth(head.score(f_val))
            hm, hs = det.znorm_params(h_val)
            zh_eval, zh_val = (h_eval - hm) / hs, (h_val - hm) / hs
            evaluate(cat, config, seed, z_eval + zh_eval, z_val + zh_val, ev, rows)
            if config in ("R1_reel", "R2_aug_classique", "R3_synthetique"):
                evaluate(cat, f"abl_tete_seule_{config}", seed, zh_eval, zh_val, ev, rows)
            r = [x for x in rows if x["config"] == config and x["seed"] == seed
                 and x["categorie"] == cat]
            msg = " ".join(f"{x['subset']}:{x['auroc_image']:.3f}/{x['aupro']:.3f}" for x in r)
            print(f"    {config:28s} pos={len(P):5d} | {msg}")
        pd.DataFrame(rows).to_csv(RESULTS / "runs.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=CFG["data"]["categories"])
    ap.add_argument("--seeds", type=int, nargs="+", default=CFG["seeds"])
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    rows: list = []
    for cat in a.categories:
        run_category(cat, a.seeds, rows)
    pd.DataFrame(rows).to_csv(RESULTS / "runs.csv", index=False)
    print("Terminé :", RESULTS / "runs.csv")


if __name__ == "__main__":
    main()
