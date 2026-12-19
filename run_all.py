"""Commande unique qui relance l'expérience principale de bout en bout.

    python run_all.py              # tout : données -> génération -> mesures -> détection -> analyse
    python run_all.py --from detection   # reprendre à une étape

Étapes (chacune est idempotente : ce qui existe déjà est sauté) :
  1. data       vérifie / extrait MVTec AD (voir scripts/download_mvtec.py)
  2. generation 120 défauts synthétiques x 3 catégories x 3 graines (+ témoin)
  3. generatif  fidélité, couverture, quasi-duplication (écrit les drapeaux de filtrage)
  4. detection  R1/R2/R3 + ablations, 3 graines
  5. analyse    agrégats, bootstrap, typologie d'erreurs, figures, tableaux LaTeX
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ["data", "generation", "generatif", "detection", "analyse"]
CMDS = {
    "data": [sys.executable, "scripts/download_mvtec.py"],
    "generation": [sys.executable, "src/generate.py"],
    "generatif": [sys.executable, "src/gen_eval.py"],
    "detection": [sys.executable, "src/run_detection.py"],
    "analyse": [sys.executable, "src/analyze.py"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STEPS, default="data")
    a = ap.parse_args()
    env = dict(os.environ, HF_HOME=str(ROOT / "cache" / "hf"), PYTHONIOENCODING="utf-8",
               PYTHONUNBUFFERED="1")
    for step in STEPS[STEPS.index(a.start):]:
        print(f"\n===== {step} =====", flush=True)
        subprocess.run(CMDS[step], cwd=ROOT, env=env, check=True)
    print("\nExpérience terminée. Résultats : results/  Figures : figures/")


if __name__ == "__main__":
    main()
