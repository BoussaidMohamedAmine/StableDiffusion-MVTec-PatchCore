# Expérience complémentaire exploratoire : adaptation LoRA

Non pré-enregistrée (décidée après les résultats principaux). Tous les paramètres sont fixés
dans `config_lora.yaml` et `PROTOCOLE_AMENDEMENT.md` avant tout lancement. Résumé des
résultats : `RESULTATS.md` ; chiffres : `results/`.

**À lancer après l'expérience principale** (`python run_all.py` dans le dossier parent),
depuis ce dossier, dans le même environnement :

    python train_lora.py      # 1 LoRA (rang 8) par catégorie, sur les K = 3 défauts réels par type connu
    python gen_lora.py        # 120 images x 3 graines : réglages seuls, LoRA, témoin
    python run_eval.py        # détection, bootstrap apparié, verdicts -> results/
    python memorisation.py    # quasi-duplication (DINOv2)

Ce code réutilise le code principal (dossier parent) en lecture seule et n'écrit que dans ce
dossier. Les poids LoRA et les images générées ne sont pas fournis : ils sont recréés par les
commandes ci-dessus.
