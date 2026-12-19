"""Planche visuelle : original R3 | réglages | (lora) | témoin grand, avec contour du masque.

    python grille_apercu.py --tag apercu --kinds reglages temoin_grand --out figures/apercu_reglages.png
"""
import argparse
import json

from lora_common import HERE, L_SYNTH, REFONTE, guard  # noqa: I001
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def zoom(img, mask, side=96):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return img
    cy, cx = int(ys.mean()), int(xs.mean())
    h = side // 2
    cy, cx = np.clip(cy, h, 256 - h), np.clip(cx, h, 256 - h)
    return img[cy - h:cy + h, cx - h:cx + h], mask[cy - h:cy + h, cx - h:cx + h]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    ap.add_argument("--kinds", nargs="+", default=["reglages", "lora", "temoin_grand"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = L_SYNTH / a.tag if a.tag else L_SYNTH
    cols = [("R3 d'origine", REFONTE / "synthetiques" / "defaut")] + [(k, root / k) for k in a.kinds]
    cats = ["cable", "transistor", "screw"]
    fig, axs = plt.subplots(len(cats) * a.n, len(cols), figsize=(2.1 * len(cols), 2.1 * len(cats) * a.n))
    for ci, cat in enumerate(cats):
        for j in range(a.n):
            r = ci * a.n + j
            for k, (lab, d) in enumerate(cols):
                ax = axs[r, k]; ax.axis("off")
                dd = d / f"seed{a.seed}" / cat
                meta = json.loads((dd / "meta.json").read_text(encoding="utf-8"))[j]
                img = np.asarray(Image.open(dd / meta["image"]).convert("RGB"))
                m = np.asarray(Image.open(dd / meta["mask"]).convert("L")) > 127
                zi, zm = zoom(img, m)
                ax.imshow(zi); ax.contour(zm, levels=[0.5], colors="red", linewidths=0.6)
                ax.set_title(f"{lab}\n{meta['defaut'][:22]} | écart {meta['ecart_moyen_masque']:.0f}",
                             fontsize=6)
    plt.tight_layout()
    out = guard(HERE / a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
