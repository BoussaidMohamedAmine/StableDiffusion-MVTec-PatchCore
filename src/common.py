"""Utilitaires communs : configuration, indexation MVTec AD, splits figés."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs" / "protocol.yaml").read_text(encoding="utf-8"))
DATA = ROOT / CFG["data"]["root"]
SIZE = CFG["data"]["image_size"]
SYNTH = ROOT / "synthetiques"
CACHE = ROOT / "cache"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SPLITS = ROOT / "configs" / "splits.json"
IMG_EXT = {".png", ".jpg", ".jpeg"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_rgb(path: str | Path, size: int = SIZE) -> Image.Image:
    return Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)


def load_mask(path: str | Path | None, size: int = SIZE) -> np.ndarray:
    if path is None or str(path) == "" or not Path(path).exists():
        return np.zeros((size, size), dtype=bool)
    m = Image.open(path).convert("L").resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(m) > 127


def gt_mask_path(cat: str, img_path: Path) -> Path | None:
    dtype = img_path.parent.name
    if dtype == "good":
        return None
    return DATA / cat / "ground_truth" / dtype / f"{img_path.stem}_mask.png"


# --------------------------------------------------------------------------
# Splits figés
# --------------------------------------------------------------------------
def defect_types(cat: str) -> dict[str, int]:
    d = DATA / cat / "test"
    return {
        t.name: len([p for p in t.iterdir() if p.suffix.lower() in IMG_EXT])
        for t in sorted(d.iterdir())
        if t.is_dir() and t.name != "good"
    }


def rare_types(cat: str) -> list[str]:
    counts = defect_types(cat)
    order = sorted(counts, key=lambda t: (counts[t], t))
    return sorted(order[: len(order) // 2])


def build_splits() -> dict:
    """Construit (une seule fois) et sauvegarde les splits déterministes."""
    rng = np.random.default_rng(CFG["data"]["split_seed"])
    k = CFG["data"]["k_real_per_known_type"]
    out = {}
    for cat in CFG["data"]["categories"]:
        rare = rare_types(cat)
        known = [t for t in defect_types(cat) if t not in rare]
        good = sorted(str(p) for p in (DATA / cat / "train" / "good").glob("*.png"))
        perm = rng.permutation(len(good))
        n_val = int(math.ceil(len(good) * CFG["data"]["val_normal_fraction"]))
        val_normal = sorted(good[i] for i in perm[:n_val])
        train_normal = sorted(good[i] for i in perm[n_val:])
        real_train, evaluation = [], []
        for t in defect_types(cat):
            imgs = sorted(str(p) for p in (DATA / cat / "test" / t).glob("*.png"))
            if t in known:
                pick = set(rng.choice(len(imgs), size=k, replace=False).tolist())
                real_train += [imgs[i] for i in sorted(pick)]
                evaluation += [imgs[i] for i in range(len(imgs)) if i not in pick]
            else:
                evaluation += imgs
        evaluation += sorted(str(p) for p in (DATA / cat / "test" / "good").glob("*.png"))
        out[cat] = {
            "known_types": known,
            "rare_types": rare,
            "train_normal": train_normal,
            "val_normal": val_normal,
            "real_train_defects": real_train,
            "evaluation": sorted(evaluation),
        }
    SPLITS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def get_splits() -> dict:
    if not SPLITS.exists():
        return build_splits()
    return json.loads(SPLITS.read_text(encoding="utf-8"))


@dataclass
class Sample:
    path: str
    label: int                     # 0 normal, 1 défaut
    dtype: str                     # 'good' ou type de défaut
    mask_path: str | None = None
    group: str = "good"            # good / known / rare / synth / aug
    meta: dict = field(default_factory=dict)


def eval_samples(cat: str) -> list[Sample]:
    s = get_splits()[cat]
    out = []
    for p in s["evaluation"]:
        p = Path(p)
        t = p.parent.name
        grp = "good" if t == "good" else ("rare" if t in s["rare_types"] else "known")
        mp = gt_mask_path(cat, p)
        out.append(Sample(str(p), int(t != "good"), t, str(mp) if mp else None, grp))
    return out


def real_train_samples(cat: str) -> list[Sample]:
    s = get_splits()[cat]
    return [
        Sample(p, 1, Path(p).parent.name, str(gt_mask_path(cat, Path(p))), "known")
        for p in s["real_train_defects"]
    ]


def synth_samples(cat: str, seed: int, kind: str = "defaut") -> list[Sample]:
    d = SYNTH / kind / f"seed{seed}" / cat
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    return [
        Sample(str(d / m["image"]), 1, m["defaut"], str(d / m["mask"]), "synth", m)
        for m in meta
    ]
