"""Schéma du protocole (figure du protocole)."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import FIGURES  # noqa: E402


def box(ax, x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=0.8, color="#333333"))


def main():
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.set_xlim(-0.015, 1.015); ax.set_ylim(0.02, 0.96); ax.axis("off")
    blue, green, orange, grey = "#dbe8f6", "#dff0e0", "#fbe5d2", "#eeeeee"
    box(ax, 0.00, 0.70, 0.17, 0.22, "MVTec AD\ntrain/good\n(normaux)", blue)
    box(ax, 0.00, 0.38, 0.17, 0.22, "K = 3 défauts réels\npar type CONNU\n(+ masques)", blue)
    box(ax, 0.00, 0.06, 0.17, 0.22, "Évaluation : types\nconnus + types RARES\n(jamais vus)", grey)
    box(ax, 0.23, 0.70, 0.22, 0.22, "SD v1.5 Inpainting\nmasques procéduraux\nsauvegardés, sans test", green)
    box(ax, 0.23, 0.38, 0.22, 0.22, "Augmentation classique\n(rotation, translation,\nphotométrie, sans flip)", orange)
    box(ax, 0.51, 0.70, 0.19, 0.22, "R3 : réel + 120\nsynthétiques", green)
    box(ax, 0.51, 0.38, 0.19, 0.22, "R2 : réel + 120\ncopies augmentées", orange)
    box(ax, 0.51, 0.06, 0.19, 0.22, "R1 : réel seul", blue)
    box(ax, 0.76, 0.52, 0.24, 0.40, "Détecteur\nPatchCore (normaux)\n+ tête logistique\n(patchs défectueux)\nfusion z-score", "#f3f3f3")
    box(ax, 0.76, 0.06, 0.24, 0.36, "Utilité : AUROC / AUPRO\nsur types rares\nFidélité : KID, couverture\nRisque : quasi-duplication\n(DINOv2, seuil réel→réel)", "#fff7d6")
    arrow(ax, (0.17, 0.81), (0.23, 0.81))
    arrow(ax, (0.17, 0.49), (0.23, 0.49))
    arrow(ax, (0.45, 0.81), (0.51, 0.81))
    arrow(ax, (0.45, 0.49), (0.51, 0.49))
    arrow(ax, (0.17, 0.42), (0.51, 0.17))
    for y in (0.81, 0.49, 0.17):
        arrow(ax, (0.70, y), (0.76, 0.72 if y > 0.3 else 0.60))
    arrow(ax, (0.88, 0.52), (0.88, 0.42))
    arrow(ax, (0.17, 0.12), (0.76, 0.12))
    fig.tight_layout(pad=0.1)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "fig_protocole.png", dpi=220)


if __name__ == "__main__":
    main()
