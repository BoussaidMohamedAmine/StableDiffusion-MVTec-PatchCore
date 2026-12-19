"""Génération des trois jeux : reglages, lora, temoin_grand.

    python gen_lora.py --kinds reglages temoin_grand --n 8 --seeds 42 --tag apercu
    python gen_lora.py                      # tout (120 x 3 catégories x 3 graines x 3 jeux)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lora_common import (C, L_LORA, L_SYNTH, LCFG, MODEL_DIR, guard, merge_lora,  # noqa: I001
                         type_prompt)
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from safetensors.torch import load_file

from src.generate import DEFECTS, composite, object_mask, pick_point

G = LCFG["generation"]
DSIZE = G["diffusion_size"]
SIZE = C.SIZE
CATS = C.CFG["data"]["categories"]


def big_mask(img: Image.Image, rng, cat: str) -> Image.Image:
    """Grand masque : disque centré sur l'objet, découpé selon la forme de l'objet."""
    obj = object_mask(img, cat)
    objd = np.asarray(Image.fromarray((obj * 255).astype(np.uint8))
                      .filter(ImageFilter.MaxFilter(G["mask_dilate_px"]))) > 127
    lo, hi = G["mask_frac"]
    a = None
    for _ in range(30):
        x, y = pick_point(rng, obj)
        r = rng.uniform(*G["mask_radius"])
        m = Image.new("L", (DSIZE, DSIZE), 0)
        ImageDraw.Draw(m).ellipse((x - r, y - r, x + r, y + r), fill=255)
        a = (np.asarray(m) > 127) & objd
        if lo < a.mean() < hi:
            break
    return Image.fromarray((a * 255).astype(np.uint8))


def load_pipe(cat: str | None, device):
    from diffusers import StableDiffusionInpaintPipeline
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        str(MODEL_DIR), torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False, local_files_only=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    # pas d attention_slicing : SDPA suffit en 8 Go et va plus vite
    if cat is not None:
        L = LCFG["lora"]
        st = load_file(str(L_LORA / f"{cat}.safetensors"))
        n = merge_lora(pipe.unet, st, L["rank"], L["alpha"], L["targets"])
        print(f"  LoRA {cat} fusionné dans {n} couches")
    return pipe


def generate(cat, seed, kind, n, pipe, device, root: Path, batch=4):
    out = guard(root / kind / f"seed{seed}" / cat)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    cat_idx = CATS.index(cat)
    rng = np.random.default_rng(seed * 1000 + cat_idx)   # identique pour les 3 jeux
    sp = C.get_splits()[cat]
    bases_all, known = sp["train_normal"], sp["known_types"]
    meta, t0 = [], time.time()
    for start in range(0, n, batch):
        idx = list(range(start, min(n, start + batch)))
        bases, inpaint, prompts, items = [], [], [], []
        for i in idx:
            bpath = bases_all[int(rng.integers(len(bases_all)))]
            base = Image.open(bpath).convert("RGB").resize((DSIZE, DSIZE), Image.Resampling.LANCZOS)
            dil = big_mask(base, rng, cat).filter(ImageFilter.MaxFilter(G["mask_dilate_px"]))
            if kind == "lora":
                name = known[i % len(known)]
                prompt = type_prompt(cat, name)
            elif kind == "reglages":
                name, _, prompt = DEFECTS[cat][i % len(DEFECTS[cat])]
            else:
                name, prompt = "temoin", LCFG["temoin_prompt"]
            bases.append(base); inpaint.append(dil); prompts.append(prompt)
            items.append((i, name, bpath))
        g = torch.Generator(device=device.type).manual_seed(seed * 100_000 + cat_idx * 10_000 + start)
        neg = G["negative_prompt"]
        imgs = pipe(prompt=prompts, negative_prompt=None if neg is None else [neg] * len(prompts),
                    image=bases, mask_image=inpaint, height=DSIZE, width=DSIZE,
                    num_inference_steps=G["steps"], guidance_scale=G["guidance_scale"],
                    generator=g).images
        for (i, name, bpath), base, dil, img, pr in zip(items, bases, inpaint, imgs, prompts):
            if G["composite_outside_mask"]:
                img = composite(base, img, dil)
            img.resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(out / f"synth_{i:03d}.png")
            dil.resize((SIZE, SIZE), Image.Resampling.NEAREST).save(out / "masks" / f"synth_{i:03d}_mask.png")
            a, b = np.asarray(base, np.float32), np.asarray(img, np.float32)
            mm = np.asarray(dil) > 127
            meta.append({"image": f"synth_{i:03d}.png", "mask": f"masks/synth_{i:03d}_mask.png",
                         "defaut": name, "prompt": pr, "base": Path(bpath).name,
                         "surface_pct": float(100 * mm.mean()),
                         "ecart_moyen_masque": float(np.abs(a[mm] - b[mm]).mean())})
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    e = np.array([m["ecart_moyen_masque"] for m in meta]); s = np.array([m["surface_pct"] for m in meta])
    print(f"[{kind} seed={seed}] {cat}: {len(meta)} img en {time.time() - t0:.0f}s | "
          f"surface médiane {np.median(s):.1f} % | écart médian {np.median(e):.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", default=LCFG["kinds"])
    ap.add_argument("--seeds", type=int, nargs="+", default=LCFG["seeds"])
    ap.add_argument("--categories", nargs="+", default=CATS)
    ap.add_argument("--n", type=int, default=LCFG["n_per_category"])
    ap.add_argument("--tag", default="", help="sous-dossier (ex. apercu)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    root = L_SYNTH / a.tag if a.tag else L_SYNTH
    device = torch.device("cuda")
    for kind in a.kinds:
        pipe = None if kind == "lora" else load_pipe(None, device)
        for cat in a.categories:
            todo = [s for s in a.seeds
                    if a.force or not (root / kind / f"seed{s}" / cat / "meta.json").exists()]
            if not todo:
                continue
            if kind == "lora":
                pipe = load_pipe(cat, device)
            for seed in todo:
                C.set_seed(seed)
                generate(cat, seed, kind, a.n, pipe, device, root)
            if kind == "lora":
                del pipe; pipe = None; torch.cuda.empty_cache()
        del pipe; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
