"""Détection (même détecteur que l'expérience principale) puis comparaisons bootstrap.

    python run_eval.py            # détection + analyse
    python run_eval.py --analyse  # analyse seule
Sorties : results/runs.csv, results/raw/, results/comparaisons.csv, results/resume.csv
"""
from __future__ import annotations

import argparse
import time

from lora_common import C, L_RESULTS, LCFG, REFONTE, det  # noqa: I001
import numpy as np
import pandas as pd
import torch

import src.run_detection as rd
from src import metrics as M

rd.RESULTS = L_RESULTS
CATS = C.CFG["data"]["categories"]
SEEDS = LCFG["seeds"]
B = C.CFG["metrics"]["bootstrap_resamples"]
REF_RES = REFONTE / "results"
NEW = ["R1_reel", "R3_reglages", "R3_lora", "temoin_grand"]
REF = ["R2_aug_classique", "R3_synthetique", "abl_temoin_inpainting"]   # lus en lecture seule
PAIRS = [("R3_lora", "R1_reel"), ("R3_lora", "temoin_grand"), ("R3_lora", "R2_aug_classique"),
         ("R3_reglages", "R1_reel"), ("R3_lora", "R3_reglages"), ("temoin_grand", "R1_reel"),
         ("R3_lora", "R3_synthetique")]


def configs_for(cat, seed):
    real = C.real_train_samples(cat)
    return {"R1_reel": real,
            "R3_reglages": real + C.synth_samples(cat, seed, "reglages"),
            "R3_lora": real + C.synth_samples(cat, seed, "lora"),
            "temoin_grand": real + C.synth_samples(cat, seed, "temoin_grand")}


def run_category(cat, rows):
    sp = C.get_splits()[cat]
    ev = C.eval_samples(cat)
    f_train, f_val = det.features(sp["train_normal"]), det.features(sp["val_normal"])
    f_eval = det.features([s.path for s in ev])
    for seed in SEEDS:
        C.set_seed(seed); t1 = time.time()
        pc = det.PatchCore(f_train, seed)
        pc_eval, pc_val = det.upsample_smooth(pc.score(f_eval)), det.upsample_smooth(pc.score(f_val))
        mu, sd = det.znorm_params(pc_val)
        z_eval, z_val = (pc_eval - mu) / sd, (pc_val - mu) / sd
        del pc; torch.cuda.empty_cache()
        print(f"[{cat}] seed={seed} PatchCore {time.time() - t1:.0f}s", flush=True)
        for config, pos in configs_for(cat, seed).items():
            C.set_seed(seed)
            f_pos = det.features([s.path for s in pos], cache=False)
            P, Nn = det.build_head_data(f_pos, det.patch_mask([s.mask_path for s in pos]), f_train, seed)
            head = det.LogisticHead(P, Nn, seed)
            h_eval, h_val = det.upsample_smooth(head.score(f_eval)), det.upsample_smooth(head.score(f_val))
            hm, hs = det.znorm_params(h_val)
            rd.evaluate(cat, config, seed, z_eval + (h_eval - hm) / hs, z_val + (h_val - hm) / hs, ev, rows)
            r = [x for x in rows if x["config"] == config and x["seed"] == seed and x["categorie"] == cat]
            print(f"    {config:14s} " + " ".join(f"{x['subset']}:{x['auroc_image']:.3f}/{x['aupro']:.3f}"
                                             for x in r), flush=True)
        pd.DataFrame(rows).to_csv(L_RESULTS / "runs.csv", index=False)


# --------------------------------------------------------------------------
def load_raw(cat, config, seed):
    base = REF_RES if config in REF else L_RESULTS
    z = np.load(base / "raw" / f"{cat}_{config}_{seed}.npz")
    H = {k: z[k].astype(float) for k in ("hn", "ha", "hc")}
    H["owner"] = z["owner"]
    return z["scores"], z["labels"], z["groups"], H


_BOOT = {}


def boot(cat, config, seed, subset, W):
    k = (cat, config, seed, subset)
    if k not in _BOOT:
        s, y, g, H = load_raw(cat, config, seed)
        sel = np.ones(len(s), bool) if subset == "all" else np.isin(g, ["good", subset])
        res = [M.compute(s, y, H, sel, w) for w in W]
        _BOOT[k] = {m: np.array([r[m] for r in res]) for m in ("auroc_image", "aupro")}
    return _BOOT[k]


def analyse():
    mine = pd.read_csv(L_RESULTS / "runs.csv")
    ref = pd.read_csv(REF_RES / "runs.csv")
    runs = pd.concat([mine, ref[ref.config.isin(REF + ["R1_reel"])].assign(
        config=lambda d: d.config.where(d.config != "R1_reel", "R1_reel_original"))])
    runs.to_csv(L_RESULTS / "runs_avec_reference.csv", index=False)
    res = runs.groupby(["categorie", "subset", "config"])[["auroc_image", "aupro"]].agg(["mean", "std"])
    res.columns = [f"{a}_{b}" for a, b in res.columns]
    res.round(4).to_csv(L_RESULTS / "resume.csv")
    rows = []
    for cat in CATS:
        n = len(load_raw(cat, "R1_reel", SEEDS[0])[0])
        W = M.bootstrap_weights(n, B, seed=123)
        for a, b in PAIRS:
            for subset in ("rare", "known", "all"):
                for m in ("auroc_image", "aupro"):
                    q = lambda c: runs[(runs.categorie == cat) & (runs.config == c)
                                       & (runs.subset == subset)].set_index("seed")[m]
                    d = (q(a) - q(b)).dropna()
                    bd = np.mean([boot(cat, a, s, subset, W)[m] - boot(cat, b, s, subset, W)[m]
                                  for s in SEEDS], axis=0)
                    lo, hi = np.nanpercentile(bd, [2.5, 97.5])
                    mean, sd = float(d.mean()), float(d.std(ddof=1))
                    v = ("gain" if mean > 0 and lo > 0 and abs(mean) > sd else
                         "perte" if mean < 0 and hi < 0 and abs(mean) > sd else "non significatif")
                    rows.append({"categorie": cat, "comparaison": f"{a} - {b}", "subset": subset,
                                 "metrique": m, "delta_moyen": mean, "std_graines": sd,
                                 "ic95_bas": lo, "ic95_haut": hi, "verdict": v})
    comp = pd.DataFrame(rows)
    comp.round(4).to_csv(L_RESULTS / "comparaisons.csv", index=False)
    print(res.round(3).to_string())
    print(comp[comp.subset == "rare"].round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    L_RESULTS.mkdir(exist_ok=True)
    if not a.analyse:
        rows = []
        for cat in CATS:
            run_category(cat, rows)
    analyse()


if __name__ == "__main__":
    main()
