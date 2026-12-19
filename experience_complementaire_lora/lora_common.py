"""Chemins et isolation : importe le code principal (dossier parent) en LECTURE SEULE et
redirige toutes les écritures (cache de features, synthétiques, résultats)
vers IND3_lora/."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.dont_write_bytecode = True

import torch  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
REFONTE = HERE.parent   # code principal (dossier parent)
sys.path.insert(0, str(REFONTE))

LCFG = yaml.safe_load((HERE / "config_lora.yaml").read_text(encoding="utf-8"))
MODEL_DIR = (HERE / LCFG["model_dir"]).resolve()
L_CACHE = HERE / "cache"
L_SYNTH = HERE / "synthetiques"
L_RESULTS = HERE / "results"
L_FIG = HERE / "figures"
L_LORA = HERE / "lora"

import src.common as C  # noqa: E402

C.CACHE, C.SYNTH, C.RESULTS, C.FIGURES = L_CACHE, L_SYNTH, L_RESULTS, L_FIG
import src.detector as det  # noqa: E402

det.CACHE = L_CACHE


def guard(path: Path) -> Path:
    """Refuse toute écriture dans le code principal (hors de ce dossier)."""
    p = Path(path).resolve()
    if HERE.resolve() in p.parents or p == HERE.resolve():
        return p
    if REFONTE.resolve() in p.parents or p == REFONTE.resolve():
        raise RuntimeError(f"Écriture interdite dans le code principal : {p}")
    return p


# --------------------------------------------------------------------------
# LoRA minimal (pas de dépendance à peft)
# --------------------------------------------------------------------------
class LoRALinear(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.A = torch.nn.Linear(base.in_features, r, bias=False)
        self.B = torch.nn.Linear(r, base.out_features, bias=False)
        torch.nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        torch.nn.init.zeros_(self.B.weight)
        self.scale = alpha / r

    def forward(self, x, *a, **k):
        return self.base(x) + self.B(self.A(x)) * self.scale


def _targets(unet, names):
    from diffusers.models.attention_processor import Attention
    for mname, mod in unet.named_modules():
        if isinstance(mod, Attention):
            for t in names:
                if t == "to_out.0":
                    yield f"{mname}.to_out.0", mod.to_out, 0
                else:
                    yield f"{mname}.{t}", mod, t


def inject_lora(unet, r, alpha, names):
    layers = {}
    for key, parent, attr in _targets(unet, names):
        base = parent[attr] if isinstance(attr, int) else getattr(parent, attr)
        lin = LoRALinear(base, r, alpha).to(base.weight.device, torch.float32)
        if isinstance(attr, int):
            parent[attr] = lin
        else:
            setattr(parent, attr, lin)
        layers[key] = lin
    return layers


@torch.no_grad()
def merge_lora(unet, state: dict, r, alpha, names) -> int:
    """Fusionne W <- W + scale * B @ A dans l'UNet (inférence)."""
    n = 0
    for key, parent, attr in _targets(unet, names):
        base = parent[attr] if isinstance(attr, int) else getattr(parent, attr)
        A, B = state[f"{key}.A"].float(), state[f"{key}.B"].float()
        dW = (B @ A) * (alpha / r)
        base.weight.add_(dW.to(base.weight.device, base.weight.dtype))
        n += 1
    return n


def type_prompt(cat: str, dtype: str) -> str:
    return LCFG["prompt_template"].format(cat=cat, type=dtype.replace("_", " "))
