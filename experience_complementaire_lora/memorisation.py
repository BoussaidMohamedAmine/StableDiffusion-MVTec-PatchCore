"""Le LoRA invente-t-il des défauts ou recopie-t-il ses 6 à 12 images d'entraînement ?

Même mesure que src/gen_eval.py du code principal : distance cosinus DINOv2 entre
découpes centrées sur le défaut et le plus proche des K défauts réels d'entraînement.
Seuil de quasi-copie tau = 5e centile des distances réel tenu à l'écart -> réel K.
Témoin positif : les copies augmentées de R2 (de vraies copies, par construction).
Sortie : results/memorisation.csv
"""
import glob
import json
from pathlib import Path

from lora_common import C, L_RESULTS, L_SYNTH, REFONTE, guard  # noqa: I001
import numpy as np
import pandas as pd
import torch
import torchvision

from src.gen_eval import crop

DEV = torch.device("cuda")
DINO = glob.glob(str(REFONTE / "cache/hf/hub/models--facebook--dinov2-small/snapshots/*"))[0]


def samples_from(d: Path):
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return [C.Sample(str(d / m["image"]), 1, m["defaut"], str(d / m["mask"]), "x", m) for m in meta]


@torch.no_grad()
def embed(model, samples):
    tf = torchvision.transforms.Compose([torchvision.transforms.ToTensor(),
                                         torchvision.transforms.Normalize([0.485, 0.456, 0.406],
                                                                          [0.229, 0.224, 0.225])])
    out = []
    for k in range(0, len(samples), 32):
        x = torch.stack([tf(crop(s, 224)) for s in samples[k:k + 32]]).to(DEV)
        out.append(torch.nn.functional.normalize(model(pixel_values=x).last_hidden_state[:, 0], dim=1).cpu().numpy())
    return np.concatenate(out)


def main():
    from transformers import AutoModel
    model = AutoModel.from_pretrained(DINO, local_files_only=True).to(DEV).eval()
    rows = []
    for cat in C.CFG["data"]["categories"]:
        K = C.real_train_samples(cat)
        ref = [s for s in C.eval_samples(cat) if s.group == "known"]   # galerie de mesure seulement
        eK, eref = embed(model, K), embed(model, ref)
        tau = float(np.percentile((1 - eref @ eK.T).min(1), 5))
        for seed in C.CFG["seeds"]:
            sets = {"R2_copies_augmentees": REFONTE / "cache/aug" / f"seed{seed}" / cat,
                    "R3_origine": REFONTE / "synthetiques/defaut" / f"seed{seed}" / cat,
                    "reglages": L_SYNTH / "reglages" / f"seed{seed}" / cat,
                    "lora": L_SYNTH / "lora" / f"seed{seed}" / cat}
            for name, d in sets.items():
                e = embed(model, samples_from(d))
                D = np.sort(1 - e @ eK.T, axis=1)
                d1, d2 = D[:, 0], D[:, 1]
                rows.append({"categorie": cat, "seed": seed, "jeu": name, "tau": tau,
                             "dist_mediane": float(np.median(d1)),
                             "pct_quasi_copies": 100 * float((d1 < tau).mean()),
                             "pct_ratio_d1_d2_<1/3": 100 * float((d1 / np.maximum(d2, 1e-9) < 1 / 3).mean())})
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(guard(L_RESULTS / "memorisation.csv"), index=False)
    print(df.groupby(["categorie", "jeu"])[["dist_mediane", "pct_quasi_copies", "pct_ratio_d1_d2_<1/3"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
