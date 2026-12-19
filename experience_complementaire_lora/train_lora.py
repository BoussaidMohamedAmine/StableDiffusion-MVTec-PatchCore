"""Entraînement d'un LoRA par catégorie sur SD v1.5 inpainting.

Données : UNIQUEMENT real_train_defects (K = 3 par type connu). Vérifié avant l'entraînement.

    python train_lora.py --categories cable transistor screw
    python train_lora.py --categories transistor --micro_steps 20   # test rapide (non sauvegardé)
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from lora_common import C, L_LORA, LCFG, MODEL_DIR, guard, inject_lora, type_prompt  # noqa: I001
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from safetensors.torch import save_file

L = LCFG["lora"]
RES = L["resolution"]


def check_no_leak(cat: str, samples) -> None:
    sp = C.get_splits()[cat]
    ev = set(map(str, sp["evaluation"]))
    for s in samples:
        t = Path(s.path).parent.name
        assert str(s.path) not in ev, f"fuite : {s.path} est une image d'évaluation"
        assert t in sp["known_types"], f"fuite : {t} n'est pas un type connu"
        assert t not in sp["rare_types"]
    assert len(samples) == 3 * len(sp["known_types"])


def load_examples(cat):
    samples = C.real_train_samples(cat)
    check_no_leak(cat, samples)
    ex = []
    big = L["random_crop_from"]
    for s in samples:
        img = Image.open(s.path).convert("RGB").resize((big, big), Image.Resampling.LANCZOS)
        m = Image.open(s.mask_path).convert("L").resize((big, big), Image.Resampling.NEAREST)
        m = m.filter(ImageFilter.MaxFilter(L["mask_dilate_px"]))
        ex.append((np.asarray(img), np.asarray(m) > 127, type_prompt(cat, s.dtype), s.dtype))
    return ex


def batch_from(ex, rng):
    img, m, prompt, _ = ex[rng.randrange(len(ex))]
    off = L["random_crop_from"] - RES
    y, x = rng.randint(0, off), rng.randint(0, off)
    img, m = img[y:y + RES, x:x + RES], m[y:y + RES, x:x + RES]
    t = torch.from_numpy(img.copy()).permute(2, 0, 1).float()[None] / 127.5 - 1
    mk = torch.from_numpy(m.copy()).float()[None, None]
    return t, mk, prompt


def train(cat, micro_steps, save=True):
    from diffusers import DDPMScheduler, StableDiffusionInpaintPipeline
    torch.manual_seed(L["train_seed"]); rng = random.Random(L["train_seed"])
    dev = torch.device("cuda")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        str(MODEL_DIR), torch_dtype=torch.float16, variant="fp16",
        safety_checker=None, requires_safety_checker=False, local_files_only=True)
    unet, vae, te, tok = pipe.unet.to(dev), pipe.vae.to(dev), pipe.text_encoder.to(dev), pipe.tokenizer
    sched = DDPMScheduler.from_pretrained(str(MODEL_DIR), subfolder="scheduler")
    for mdl in (unet, vae, te):
        mdl.requires_grad_(False)
    layers = inject_lora(unet, L["rank"], L["alpha"], L["targets"])
    params = [p for lyr in layers.values() for p in (lyr.A.weight, lyr.B.weight)]
    for p in params:
        p.requires_grad_(True)
    unet.enable_gradient_checkpointing(); unet.train()
    opt = torch.optim.AdamW(params, lr=L["lr"], weight_decay=L["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    ex = load_examples(cat)
    print(f"[{cat}] {len(ex)} défauts réels : {sorted({e[3] for e in ex})} | "
          f"{len(layers)} couches LoRA, {sum(p.numel() for p in params) / 1e6:.2f} M paramètres", flush=True)

    @torch.no_grad()
    def emb(prompt):
        ids = tok(prompt, padding="max_length", max_length=tok.model_max_length,
                  truncation=True, return_tensors="pt").input_ids.to(dev)
        return te(ids)[0]

    cache_emb = {p: emb(p) for p in {e[2] for e in ex}}
    sf = vae.config.scaling_factor
    t0, losses = time.time(), []
    for step in range(micro_steps):
        img, mk, prompt = batch_from(ex, rng)
        img, mk = img.to(dev, torch.float16), mk.to(dev, torch.float16)
        with torch.no_grad():
            lat = vae.encode(img).latent_dist.sample() * sf
            mlat = vae.encode(img * (mk < 0.5)).latent_dist.sample() * sf
        m64 = F.interpolate(mk, size=lat.shape[-2:])
        noise = torch.randn_like(lat)
        ts = torch.randint(0, sched.config.num_train_timesteps, (1,), device=dev)
        noisy = sched.add_noise(lat, noise, ts)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = unet(torch.cat([noisy, m64, mlat], 1), ts, encoder_hidden_states=cache_emb[prompt]).sample
            loss = F.mse_loss(pred.float(), noise.float()) / L["grad_accum"]
        scaler.scale(loss).backward()
        losses.append(loss.item() * L["grad_accum"])
        if (step + 1) % L["grad_accum"] == 0:
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
        if (step + 1) % 200 == 0 or step == micro_steps - 1:
            el = time.time() - t0
            print(f"  pas {step + 1}/{micro_steps} perte moy. {np.mean(losses[-200:]):.4f} "
                  f"| {el / (step + 1):.2f} s/pas | VRAM max {torch.cuda.max_memory_allocated() / 1e9:.1f} Go",
                  flush=True)
    if save:
        st = {}
        for k, lyr in layers.items():
            st[f"{k}.A"] = lyr.A.weight.detach().cpu().contiguous()
            st[f"{k}.B"] = lyr.B.weight.detach().cpu().contiguous()
        out = guard(L_LORA / f"{cat}.safetensors")
        save_file(st, str(out))
        (L_LORA / f"{cat}_log.json").write_text(json.dumps(
            {"micro_steps": micro_steps, "seconds": time.time() - t0, "losses": losses,
             "train_images": [str(C.real_train_samples(cat)[i].path) for i in range(len(ex))]}, indent=1),
            encoding="utf-8")
        print(f"  -> {out}", flush=True)
    del pipe, unet, vae, te; torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", default=C.CFG["data"]["categories"])
    ap.add_argument("--micro_steps", type=int, default=L["micro_steps"])
    a = ap.parse_args()
    save = a.micro_steps == L["micro_steps"]
    for cat in a.categories:
        if save and (L_LORA / f"{cat}.safetensors").exists():
            print("skip", cat); continue
        train(cat, a.micro_steps, save)


if __name__ == "__main__":
    main()
