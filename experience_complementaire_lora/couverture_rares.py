"""Les défauts LoRA ressemblent-ils aux défauts RARES (jamais vus) ou seulement aux connus ?

Mesure seulement (les défauts réels de test ne servent jamais à entraîner) :
couverture de Naeem et al. (k = 5, distance cosinus DINOv2 sur découpes centrées
sur le défaut) : part des vrais défauts d'un groupe ayant au moins une image
générée dans leur voisinage. Calculée séparément pour les défauts réels connus et rares.
Sortie : results/couverture_rares.csv
"""
from lora_common import C, L_RESULTS, L_SYNTH, REFONTE, guard  # noqa: I001
import numpy as np
import pandas as pd
import torch

from memorisation import DINO, embed, samples_from

K = 5


def coverage(real, fake):
    drr = 1 - real @ real.T
    np.fill_diagonal(drr, np.inf)
    radius = np.sort(drr, 1)[:, K - 1]
    return float(((1 - real @ fake.T).min(1) < radius).mean()), float(np.median((1 - real @ fake.T).min(1)))


def main():
    from transformers import AutoModel
    model = AutoModel.from_pretrained(DINO, local_files_only=True).to("cuda").eval()
    rows = []
    for cat in C.CFG["data"]["categories"]:
        ev = C.eval_samples(cat)
        e = {g: embed(model, [s for s in ev if s.group == g]) for g in ("known", "rare")}
        for seed in C.CFG["seeds"]:
            sets = {"R3_origine": REFONTE / "synthetiques/defaut" / f"seed{seed}" / cat,
                    "temoin_grand": L_SYNTH / "temoin_grand" / f"seed{seed}" / cat,
                    "lora": L_SYNTH / "lora" / f"seed{seed}" / cat}
            for name, d in sets.items():
                f = embed(model, samples_from(d))
                for g in ("known", "rare"):
                    cov, dmed = coverage(e[g], f)
                    rows.append({"categorie": cat, "seed": seed, "jeu": name, "groupe": g,
                                 "couverture": cov, "dist_mediane": dmed})
    df = pd.DataFrame(rows)
    df.to_csv(guard(L_RESULTS / "couverture_rares.csv"), index=False)
    print(df.groupby(["categorie", "groupe", "jeu"])[["couverture", "dist_mediane"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
