# Amendement 2 : expérience exploratoire « LoRA + réglages » (IND3_lora)

Rédigé le 16 décembre 2026, **avant** tout lancement de génération ou d'entraînement dans ce dossier.

## Statut

Cette expérience est **exploratoire et non pré-enregistrée**. Les résultats de l'expérience principale (IND3_refonte) étaient déjà connus quand elle a été décidée : le témoin « surface intacte » fait aussi bien que R3, donc Stable Diffusion v1.5 sans adaptation ne crée pas de vrais défauts. Rien de ce qui suit ne remplace ni ne modifie les résultats principaux. Tout gain éventuel sera présenté comme une piste, pas comme une conclusion.

## Question

Si on apprend à Stable Diffusion à quoi ressemble un défaut MVTec (LoRA entraîné sur les seuls défauts réels autorisés), les défauts générés deviennent-ils utiles, c'est-à-dire meilleurs que le témoin et que R1 ?

## Isolation

- Tout est écrit dans `IND3_lora/`. Rien n'est écrit dans `IND3_refonte/`.
- Le code de `IND3_refonte/src` est importé en lecture seule. Le cache de features du détecteur et les résultats sont redirigés vers `IND3_lora/cache` et `IND3_lora/results`.
- Le modèle Stable Diffusion est lu depuis le cache local existant (aucun téléchargement, mode hors ligne).

## Ce qui change (tous les paramètres sont fixés dans `config_lora.yaml`)

1. **Réglages gratuits** (sans entraînement) : prompt négatif retiré, guidance 7,5 → 10, grands masques qui suivent la forme de l'objet (1,5 à 8 % de l'image au lieu de 0,3 à 1,7 %).
2. **LoRA** sur SD v1.5 inpainting, un par catégorie, rang 8, 2000 passes (500 mises à jour), lr 1e-4, graine 0.
3. **Données du LoRA** : uniquement les `real_train_defects` de `configs/splits.json` (K = 3 par type connu : 12 images pour cable, 6 pour transistor, 9 pour screw). Jamais d'image d'évaluation, jamais de type rare. Le script vérifie cette règle avant d'entraîner.

## Jeux générés (120 images × 3 catégories × 3 graines chacun)

| Jeu | LoRA | Prompt | Rôle |
|---|---|---|---|
| `reglages` | non | défauts d'origine | effet des seuls réglages |
| `lora` | oui | un type connu par image | méthode testée |
| `temoin_grand` | non | « surface intacte » | placebo pour les grands masques |

Les trois jeux utilisent les mêmes images de base et les mêmes masques pour une graine donnée.

## Évaluation

Même détecteur, mêmes graines (42, 43, 44), mêmes images de test, mêmes métriques (AUROC image, AUPRO ; sous-ensembles all, known, rare) que le protocole principal. R1 est recalculé pour vérifier qu'on retrouve les mêmes chiffres. R2 est lu dans les résultats principaux.

Comparaisons déclarées à l'avance : R3_lora − R1, R3_lora − témoin_grand, R3_lora − R2, R3_reglages − R1, R3_lora − R3_reglages. Règle de décision du protocole : moyenne positive, IC 95 % bootstrap apparié (1000 tirages) qui exclut 0, et écart supérieur à l'écart-type entre graines.

## Limites connues à l'avance

- Le LoRA ne voit que les types connus. On ne s'attend pas à ce qu'il aide beaucoup sur les types rares, qui sont la question principale.
- Avec 6 à 12 images, le LoRA peut recopier les défauts réels plutôt qu'en inventer.
- Le LoRA est entraîné une seule fois (graine 0). Les 3 graines ne font varier que la génération et le détecteur.
