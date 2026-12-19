"""Génération de défauts synthétiques par Stable Diffusion Inpainting.

Entrées : uniquement les images `train_normal` (train/good hors validation).
Masques procéduraux SAUVEGARDÉS (ils servent d'étiquettes pixel au détecteur).
Les prompts ne nomment que des types de défaut « connus » ou des dommages
génériques : les types rares ne sont jamais nommés.

kind = "defaut"  : prompts de défaut (régime R3)
kind = "temoin"  : même image, même masque, prompt « surface intacte »
                   (ablation : mesure l'effet des seuls artefacts d'inpainting)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CFG, SIZE, SYNTH, get_splits, set_seed  # noqa: E402

G = CFG["generator"]
DSIZE = G["diffusion_size"]

NEG = ("cartoon, illustration, drawing, painting, text, watermark, blurry, "
       "low quality, multiple objects, unrealistic")
TEMOIN_PROMPT = ("clean intact undamaged surface, same material and color, "
                 "seamless, realistic industrial photograph, high detail")

# (nom, forme du masque, prompt). Uniquement types CONNUS + dommages génériques.
DEFECTS = {
    "cable": [
        ("isolant_interne_coupe", "coupure",
         "macro photo of an electrical wire with a cut in its colored insulation "
         "exposing shiny copper strands, industrial defect"),
        ("brins_tordus", "fissure",
         "macro photo of bent copper wire strands sticking out of a cable, "
         "industrial defect"),
        ("dommage_generique", "tache",
         "macro photo of a damaged cable surface with scratches and torn plastic, "
         "industrial defect"),
    ],
    "transistor": [
        ("boitier_endommage", "eclat",
         "macro photo of a black plastic transistor case with a crack and a "
         "chipped corner, industrial defect"),
        ("rayure_boitier", "fissure",
         "macro photo of a deep scratch on black plastic electronic component, "
         "industrial defect"),
        ("dommage_generique", "tache",
         "macro photo of a burnt and damaged electronic component surface, "
         "industrial defect"),
    ],
    "screw": [
        ("pointe_abimee", "eclat",
         "macro photo of a damaged deformed metal screw tip, industrial defect"),
        ("rayure_tete", "fissure",
         "macro photo of a deep scratch on a metal screw head, industrial defect"),
        ("rayure_col", "fissure",
         "macro photo of a scratch on the smooth neck of a metal screw, "
         "industrial defect"),
    ],
}


# --------------------------------------------------------------------------
# Masques procéduraux
# --------------------------------------------------------------------------
def object_mask(img: Image.Image, cat: str) -> np.ndarray:
    """Région d'intérêt où placer un défaut, propre à chaque catégorie."""
    a = np.asarray(img, dtype=np.float32)
    H, W = a.shape[:2]
    yy, xx = np.mgrid[:H, :W]
    if cat == "cable":            # les trois conducteurs, au centre de la section
        m = (xx - W / 2) ** 2 + (yy - H / 2) ** 2 < (0.30 * W) ** 2
    elif cat == "transistor":     # boîtier noir + pattes argentées (faible saturation)
        mx, mn = a.max(-1), a.min(-1)
        sat = (mx - mn) / (mx + 1e-6)
        box = (xx > 0.25 * W) & (xx < 0.75 * W) & (yy > 0.08 * H) & (yy < 0.80 * H)
        m = (sat < 0.30) & box
    else:                         # screw : objet sombre sur fond clair uniforme
        g = a.mean(-1)
        border = np.concatenate([g[:16].ravel(), g[-16:].ravel(), g[:, :16].ravel(), g[:, -16:].ravel()])
        m = (np.median(border) - g) > 30
    m = Image.fromarray((m * 255).astype(np.uint8))
    m = m.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(5))
    return np.asarray(m) > 127


def pick_point(rng, obj: np.ndarray) -> tuple[int, int]:
    m = 48
    ys, xs = np.where(obj[m:-m, m:-m])
    if len(ys) == 0:
        return int(rng.integers(DSIZE // 3, 2 * DSIZE // 3)), int(rng.integers(DSIZE // 3, 2 * DSIZE // 3))
    i = int(rng.integers(len(ys)))
    return int(xs[i] + m), int(ys[i] + m)


def draw_shape(draw, rng, shape: str, c: tuple[int, int]) -> None:
    x, y = c
    if shape == "fissure":
        pts, ang = [(x, y)], rng.uniform(0, 2 * np.pi)
        for _ in range(int(rng.integers(3, 7))):
            ang += rng.uniform(-0.6, 0.6)
            L = rng.uniform(12, 26)
            pts.append((pts[-1][0] + L * np.cos(ang), pts[-1][1] + L * np.sin(ang)))
        draw.line(pts, fill=255, width=int(rng.integers(5, 10)), joint="curve")
    elif shape == "tache":
        for _ in range(int(rng.integers(3, 7))):
            cx, cy = x + rng.normal(0, 16), y + rng.normal(0, 16)
            r = rng.uniform(6, 16)
            draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
    elif shape == "eclat":
        a = np.sort(rng.uniform(0, 2 * np.pi, 7))
        r = rng.uniform(14, 34, 7)
        draw.polygon([(x + ri * np.cos(ai), y + ri * np.sin(ai)) for ai, ri in zip(a, r)], fill=255)
    elif shape == "coupure":
        ang = rng.uniform(0, np.pi)
        L = rng.uniform(24, 48)
        dx, dy = np.cos(ang) * L, np.sin(ang) * L
        draw.line([(x - dx, y - dy), (x + dx, y + dy)], fill=255, width=int(rng.integers(10, 18)))


def make_mask(img: Image.Image, shape: str, rng, cat: str) -> Image.Image:
    """Masque procédural ; on retient le premier tirage majoritairement sur l'objet."""
    obj = object_mask(img, cat)
    for _ in range(20):
        m = Image.new("L", (DSIZE, DSIZE), 0)
        draw_shape(ImageDraw.Draw(m), rng, shape, pick_point(rng, obj))
        a = np.asarray(m) > 127
        frac = a.mean()
        on_obj = (a & obj).sum() / max(1, a.sum())
        if 0.003 < frac < 0.06 and on_obj > 0.6:
            break
    # Le défaut est restreint à l'objet (dilaté) pour rester physiquement plausible.
    objd = np.asarray(Image.fromarray((obj * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))) > 127
    return Image.fromarray(((a & objd) * 255).astype(np.uint8))


# --------------------------------------------------------------------------
def load_pipe(device):
    from diffusers import StableDiffusionInpaintPipeline
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        G["model_id"], torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()
    return pipe


def composite(base: Image.Image, gen: Image.Image, inpaint_mask: Image.Image) -> Image.Image:
    soft = np.asarray(inpaint_mask.filter(ImageFilter.GaussianBlur(3)), dtype=np.float32)[..., None] / 255
    out = soft * np.asarray(gen, np.float32) + (1 - soft) * np.asarray(base, np.float32)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def generate(cat: str, seed: int, kind: str, n: int, pipe, device, batch: int = 4) -> None:
    out = SYNTH / kind / f"seed{seed}" / cat
    (out / "masks").mkdir(parents=True, exist_ok=True)
    # Même rng pour 'defaut' et 'temoin' => mêmes bases et mêmes masques (appariement).
    cat_idx = CFG["data"]["categories"].index(cat)
    rng = np.random.default_rng(seed * 1000 + cat_idx)
    bases_all = get_splits()[cat]["train_normal"]
    specs = DEFECTS[cat]
    meta = []
    t0 = time.time()
    for start in range(0, n, batch):
        idx = list(range(start, min(n, start + batch)))
        bases, masks, inpaint, prompts, items = [], [], [], [], []
        for i in idx:
            name, shape, prompt = specs[i % len(specs)]
            bpath = bases_all[int(rng.integers(len(bases_all)))]
            base = Image.open(bpath).convert("RGB").resize((DSIZE, DSIZE), Image.Resampling.LANCZOS)
            core = make_mask(base, shape, rng, cat)
            dil = core.filter(ImageFilter.MaxFilter(9))
            bases.append(base); masks.append(core); inpaint.append(dil)
            prompts.append(TEMOIN_PROMPT if kind == "temoin" else prompt)
            items.append((i, name, bpath))
        g = torch.Generator(device=device.type).manual_seed(seed * 100_000 + cat_idx * 10_000 + start)
        imgs = pipe(prompt=prompts, negative_prompt=[NEG] * len(prompts), image=bases,
                    mask_image=inpaint, height=DSIZE, width=DSIZE,
                    num_inference_steps=G["steps"], guidance_scale=G["guidance_scale"],
                    generator=g).images
        for (i, name, bpath), base, core, dil, img in zip(items, bases, masks, inpaint, imgs):
            if G["composite_outside_mask"]:
                img = composite(base, img, dil)
            img.resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(out / f"synth_{i:03d}.png")
            lab = dil.resize((SIZE, SIZE), Image.Resampling.NEAREST)
            lab.save(out / "masks" / f"synth_{i:03d}_mask.png")
            a = np.asarray(base, np.float32); b = np.asarray(img, np.float32)
            mm = np.asarray(dil) > 127
            meta.append({
                "image": f"synth_{i:03d}.png", "mask": f"masks/synth_{i:03d}_mask.png",
                "defaut": name, "prompt": prompts[idx.index(i)], "base": Path(bpath).name,
                "surface_pct": float(100 * mm.mean()),
                "ecart_moyen_masque": float(np.abs(a[mm] - b[mm]).mean()),
            })
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[{kind} seed={seed}] {cat}: {len(meta)} images en {time.time() - t0:.0f}s -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=CFG["seeds"])
    ap.add_argument("--kinds", nargs="+", default=["defaut", "temoin"])
    ap.add_argument("--categories", nargs="+", default=CFG["data"]["categories"])
    ap.add_argument("--n", type=int, default=G["n_per_category"])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipe = load_pipe(device)
    for kind in a.kinds:
        for seed in a.seeds:
            for cat in a.categories:
                done = SYNTH / kind / f"seed{seed}" / cat / "meta.json"
                if done.exists() and not a.force:
                    print(f"skip {done}")
                    continue
                set_seed(seed)
                generate(cat, seed, kind, a.n, pipe, device)


if __name__ == "__main__":
    main()
