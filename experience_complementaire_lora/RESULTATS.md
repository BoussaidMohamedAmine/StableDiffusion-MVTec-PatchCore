# Résultats : expérience exploratoire LoRA (amendement 2)

Exploratoire, non pré-enregistrée : voir `PROTOCOLE_AMENDEMENT.md`. Test sur les vraies images MVTec jamais vues (mêmes images que l'expérience principale). Moyenne sur 3 graines. Fichiers : `results/runs_avec_reference.csv`, `results/comparaisons.csv`, `results/memorisation.csv`.

Contrôle de cohérence : R1 recalculé ici = R1 d'origine, à la 3e décimale près, pour les 3 classes.

## Défauts RARES (AUROC image / AUPRO)

| Classe | R1 réel | R2 aug. | R3 d'origine | Témoin grand | Réglages | **LoRA** |
|---|---|---|---|---|---|---|
| cable | 0,985 / 0,947 | 0,997 / 0,949 | 0,970 / 0,923 | 0,982 / 0,914 | 0,980 / 0,927 | **0,991 / 0,946** |
| transistor | 1,000 / 0,987 | 0,999 / 0,989 | 0,998 / 0,982 | 0,992 / 0,980 | 0,992 / 0,980 | **0,993 / 0,984** |
| screw | 0,969 / 0,934 | 0,963 / 0,918 | 0,883 / 0,850 | 0,904 / 0,804 | 0,899 / 0,818 | **0,979 / 0,926** |

## Verdicts (règle du protocole), sous-ensemble rare

| Comparaison | cable | transistor | screw |
|---|---|---|---|
| LoRA − témoin | gain (2 métriques) | gain AUPRO (petit) | gain (2 métriques, +0,07 / +0,12) |
| LoRA − R3 d'origine | gain (2 métriques) | n.s. | gain (2 métriques) |
| LoRA − réglages | gain AUPRO | gain AUPRO (petit) | gain (2 métriques) |
| LoRA − R1 réel | n.s. | perte AUPRO (−0,003) | n.s. |
| LoRA − R2 aug. | n.s. | perte AUPRO (−0,006) | n.s. |
| Réglages − R1 | perte AUPRO | perte AUPRO | perte (2 métriques) |

Sur les types connus, LoRA perd un peu face à R1 et R2 (AUPRO cable, screw ; AUROC screw).

## Lecture

1. Les réglages gratuits seuls n'aident pas : ils font comme le témoin et dégradent le détecteur, comme R3.
2. Avec le LoRA, le défaut généré compte enfin : LoRA bat nettement le témoin (placebo), surtout sur screw. Il répare la perte causée par R3.
3. Mais LoRA ne bat pas les seuls défauts réels (R1) ni l'augmentation classique (R2). Ajouter des défauts LoRA ne coûte plus rien, mais n'apporte pas de gain démontré sur les défauts rares.
4. Mémorisation : 0 % de quasi-copies des images d'entraînement (témoin positif R2 : 5 à 34 %).
