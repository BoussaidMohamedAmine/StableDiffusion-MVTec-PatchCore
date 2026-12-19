# SDIA2026 — IND-3 : défauts synthétiques par diffusion pour l'inspection visuelle

**Question de recherche.** Ajouter des défauts générés par diffusion améliore-t-il la
détection de défauts rares, ou ne fait-il que dupliquer les cas déjà présents dans les données ?

## Commande unique (expérience principale)

```bash
python -m venv .venv
.venv\Scripts\activate                 # Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
python run_all.py
```

`python run_all.py` relance **toute l'expérience principale** de bout en bout, en cinq étapes.
Chaque étape saute ce qui existe déjà. Pour reprendre à une étape : `python run_all.py --from detection`.

| # | Étape | Script | Ce qu'elle fait | Sortie |
|---|---|---|---|---|
| 1 | `data` | `scripts/download_mvtec.py` | télécharge MVTec AD, vérifie l'empreinte SHA-256, extrait | `data/mvtec/` |
| 2 | `generation` | `src/generate.py` | 120 défauts synthétiques (SD v1.5 Inpainting) × 3 catégories × 3 graines, + témoin « surface intacte » | `synthetiques/` (images + masques + `meta.json`) |
| 3 | `generatif` | `src/gen_eval.py` | KID / FID, couverture, quasi-duplication (DINOv2) | `results/generative_metrics.csv`, `results/dup_flags/` |
| 4 | `detection` | `src/run_detection.py` | régimes R1 / R2 / R3 + ablations, 3 graines | `results/runs.csv`, `results/predictions/`, `results/raw/` |
| 5 | `analyse` | `src/analyze.py` | moyennes, bootstrap apparié, erreurs, figures, tableaux | `results/*.csv`, `figures/`, `results/tableaux_latex/` |

Test des métriques : `python tests/test_metrics.py`.

**Prérequis.** Python 3.11, GPU NVIDIA avec CUDA 12.8 (testé sur RTX 5070 Laptop, 8 Go,
Windows 11). Le modèle `stable-diffusion-v1-5/stable-diffusion-inpainting` et DINOv2 sont
téléchargés automatiquement depuis Hugging Face au premier lancement (cache dans `cache/hf/`).

## Paramètres et graines

- Tous les paramètres sont dans `configs/protocol.yaml`, figé avant les résultats.
- Les découpages (types connus / rares, K = 3 défauts réels par type connu) sont dans
  `configs/splits.json` (graine 0).
- Graines : **42, 43, 44**. Elles agissent sur la génération, le coreset, l'augmentation et la tête.
- Versions exactes des bibliothèques : `requirements.txt`.

## Données

MVTec AD (licence CC BY-NC-SA 4.0) **n'est pas redistribuée**. L'étape 1
(`scripts/download_mvtec.py`) la télécharge depuis la source officielle (ou un miroir de
l'archive originale), vérifie l'empreinte SHA-256 et la prépare dans `data/mvtec/`.
Catégories utilisées : `cable`, `transistor`, `screw`, en 256 × 256.

## Structure du dossier

```
SDIA2026_IND-3_code/
├── README.md                  ce fichier
├── run_all.py                 commande unique (enchaîne les 5 étapes)
├── requirements.txt           environnement (versions figées)
├── configs/
│   ├── protocol.yaml          paramètres du protocole (figés)
│   └── splits.json            types connus / rares, K défauts réels
├── scripts/
│   └── download_mvtec.py      téléchargement + vérification + extraction des données
├── src/
│   ├── common.py              chemins, chargement des données et de la config
│   ├── generate.py            génération des défauts synthétiques et du témoin
│   ├── gen_eval.py            KID / FID, couverture, quasi-duplication
│   ├── detector.py            PatchCore + tête logistique supervisée
│   ├── metrics.py             AUROC image / pixel, AUPRO
│   ├── run_detection.py       régimes R1, R2, R3 et ablations
│   ├── analyze.py             agrégats, bootstrap, erreurs, figures, tableaux
│   └── fig_pipeline.py        schéma du protocole
├── tests/
│   └── test_metrics.py        test des métriques
├── results/                   résultats obtenus (CSV) et tableaux LaTeX
├── figures/                   figures produites par l'analyse
└── experience_complementaire_lora/
                               expérience exploratoire (adaptation LoRA), voir son README
```

Dossiers créés au lancement (non fournis) : `data/`, `cache/`, `synthetiques/`,
`results/raw/`, `results/predictions/`.

## Résultats principaux (types rares, moyenne sur 3 graines)

| Catégorie | R1 réel : AUROC / AUPRO | R2 augmentation classique | R3 synthétique |
|---|---|---|---|
| cable | 0,985 / 0,947 | 0,997 / 0,949 | 0,970 / 0,923 |
| transistor | 1,000 / 0,987 | 0,999 / 0,989 | 0,998 / 0,982 |
| screw | 0,969 / 0,934 | 0,963 / 0,918 | 0,883 / 0,850 |

- **Utilité : non.** Aucun gain de R3 face à R1 ou à R2.
- **Duplication : non.** 0 à 3 % de quasi-duplicats parmi les synthétiques, contre 15 à 40 %
  pour les copies augmentées (témoin positif).
- **Mécanisme.** Le témoin « surface intacte » est indiscernable de R3 : sans adaptation,
  le générateur repeint une surface normale.
