# EcoVCM-Bench

**Quel encodeur vidéo garder pour un détecteur d'objets, quand la vidéo vient d'un drone ?**

EcoVCM-Bench est un banc d'essai reproductible qui compare des encodeurs vidéo ouverts (H.264, HEVC, AV1) et le logiciel de référence MPEG VCM (VCM-RS) sur une tâche précise : la détection d'objets sur vidéo de drone. Pour chaque encodeur, il relie quatre grandeurs que l'on regarde d'habitude séparément : le **débit**, la **précision de détection** (AP50), le **temps** et l'**énergie** de la chaîne complète (encodage, décodage, détection).

| | |
|---|---|
| Données | VisDrone-VID, 10 séquences d'analyse, 24 images par séquence, 640 × 360, 30 images/s |
| Détecteur | YOLOv8x entraîné sur VisDrone, gelé (imgsz 1280), AP50 calculé par nos soins |
| Encodeurs | x264, x265, SVT-AV1, VCM-RS (VTM seul, et outils combinés, partiels) |
| Plateforme | Google Colab, GPU Tesla T4 |
| Version | V12, run « T12 » du 8 décembre 2026 |
| Auteures | Nadia Nmissi ([nmissi-nadia](https://github.com/nmissi-nadia)), Siham Elkhassal ([siham-elkhassal](https://github.com/siham-elkhassal)) |
| Encadrement | Othmane Alaoui Fdili |
| Laboratoire | LAPSSII, École Supérieure de Technologie de Safi, Université Cadi Ayyad (Maroc) |

## Sommaire

1. [Principe](#principe)
2. [Ce que le banc mesure](#ce-que-le-banc-mesure)
3. [Résultats principaux](#résultats-principaux)
4. [Organisation du dépôt](#organisation-du-dépôt)
5. [Reproduire le run](#reproduire-le-run)
6. [Protocole et garde-fous](#protocole-et-garde-fous)
7. [Limites connues](#limites-connues)
8. [Licences](#licences)

## Principe

Un encodeur vidéo classique est réglé pour des yeux humains. Ici, le destinataire est un détecteur d'objets. On compresse chaque séquence à plusieurs niveaux de qualité, on décode, puis on mesure ce que le détecteur perd par rapport à la vidéo non compressée. Le détecteur est le même partout : seule la compression change.

```mermaid
flowchart LR
    A["Séquence source<br/>VisDrone-VID (Y4M)"] --> B["Encodage<br/>x264 · x265 · SVT-AV1 · VCM-RS"]
    B --> C["Flux compressé<br/>débit en kb/s"]
    C --> D["Décodage"]
    D --> E["Détecteur gelé<br/>YOLOv8x, imgsz 1280"]
    E --> F["AP50 compressé"]
    A --> G["Détecteur gelé<br/>sur la source"]
    G --> H["AP50 de la source"]
    F --> I["Rétention<br/>AP50 compressé / AP50 source"]
    H --> I
    B -. "temps, énergie" .-> J["Coût par étape"]
    D -. "temps, énergie" .-> J
    E -. "temps, énergie" .-> J
```

La grandeur de comparaison est la **rétention** : la part de l'AP50 de la source que le détecteur conserve après compression. Elle permet de comparer des séquences dont la difficulté est très différente (AP50 de la source entre 0,31 et 0,65).

## Ce que le banc mesure

| Grandeur | Définition | Comment |
|---|---|---|
| Débit | kb/s du flux compressé | taille du flux, 24 images à 30 images/s |
| Précision | AP50 sur 6 classes (person, bicycle, car, truck, bus, motorcycle) | implémentation maison, contrôlée contre pycocotools |
| Rétention | AP50 compressé / AP50 de la source | par séquence, puis médiane |
| Temps | ms par image, par étape | horloge murale, répétitions de contrôle |
| Énergie | J par image, par étape | GPU mesuré (NVML), CPU modélisé : le total est donc une **estimation** |

Les comparaisons se font de quatre façons complémentaires, pour ne pas dépendre d'un seul point de vue.

```mermaid
flowchart TB
    R["Mesures brutes<br/>200 configurations<br/>10 séquences × 20 réglages"] --> A1["À débit égal<br/>(iso-débit)<br/>5 budgets log-espacés"]
    R --> A2["À précision égale<br/>(iso-précision)<br/>80 %, 90 %, 95 % de rétention"]
    R --> A3["BD-rate<br/>interpolation PCHIP"]
    R --> A4["Front de Pareto<br/>précision, débit, temps, énergie"]
    A1 --> S["Différences par paire<br/>bootstrap 10 000 rééchantillonnages<br/>test de Wilcoxon exact"]
    A2 --> S
    A2 --> H["Inversions de gagnant<br/>règle H préenregistrée"]
    A3 --> S
```

L'unité statistique est la **séquence** (n = 10). Les intervalles de confiance viennent d'un bootstrap (graine 2026) ; aucune correction pour comparaisons multiples n'est appliquée.

## Résultats principaux

Tous les chiffres ci-dessous sont lus dans `results/` (voir `results/synthese_resultats.md` et `results/README.md`). Ils valent pour **ce** détecteur, **ces** 10 séquences de 24 images et cette plateforme.

Rétention médiane de l'AP50 (en %) et débit médian (kb/s), par encodeur et par réglage, sur les 10 séquences (`results/benchmark_v8.csv`) :

| Encodeur | Réglage 1 | Réglage 2 | Réglage 3 | Réglage 4 |
|---|---|---|---|---|
| H.264 (CRF 20, 24, 28, 36) | 94,3 % à 2131 | 90,4 % à 1191 | 83,3 % à 662 | 42,2 % à 219 |
| HEVC (CRF 24, 32, 36, 40) | 92,6 % à 1359 | 70,4 % à 419 | 58,2 % à 228 | 40,0 % à 128 |
| AV1 (CRF 36, 42, 54, 63) | 92,8 % à 976 | 82,9 % à 690 | 78,8 % à 373 | 45,0 % à 122 |
| VCM-RS, VTM seul (quality 25, 30, 35, 40) | 92,0 % à 907 | 81,5 % à 419 | 64,9 % à 202 | 54,8 % à 101 |
| VCM-RS, outils combinés, partiel (quality 25, 30, 35, 40) | 41,6 % à 127 | 32,8 % à 70 | 15,1 % à 39 | 2,5 % à 24 |

Lecture : à environ 400 kb/s, VTM garde 81,5 % de la précision de la source, AV1 78,8 %, HEVC 70,4 %. H.264 demande 662 kb/s pour 83,3 %, et tombe à 42,2 % à 219 kb/s.

**Précision à débit égal.** L'encodeur VVC (VTM) de VCM-RS garde plus de précision que H.264 : écart d'AP50 de +0,075 (intervalle à 95 % : 0,041 à 0,110), et de +0,067 contre HEVC (0,030 à 0,102). AV1 devance H.264 de +0,042 (0,008 à 0,079), mais le test de Wilcoxon exact ne le confirme pas (p = 0,13). Les autres écarts ont un intervalle qui contient 0.

**Débit nécessaire pour garder 80 % de la précision.** Sur les séquences où la cible est atteignable, VTM demande en médiane 0,54 fois le débit de H.264 (de 0,23 à 0,66 selon la séquence, 7 séquences) et AV1 0,58 fois (de 0,28 à 1,11). HEVC ne se distingue pas de H.264 (1,04 ; de 0,37 à 1,87).

**Énergie : l'encodage change tout, la détection non.**

Énergie médiane par image et par étape, en joules (GPU mesuré, CPU modélisé à 8 W par cœur : **estimations**) :

| Encodeur | Encodage | Décodage | Détection |
|---|---|---|---|
| H.264 | 0,28 | 0,07 | 6,3 |
| HEVC | 0,40 | 0,09 | 6,3 |
| AV1 | 0,95 | 0,08 | 6,3 |
| VCM-RS, VTM seul | 76,5 | 1,1 | 6,8 |
| VCM-RS, outils combinés | 76,6 | 5,1 | 6,7 |

L'encodage de VCM-RS coûte environ 270 fois celui de H.264. La détection pèse environ 6,3 J par image avec les encodeurs classiques : elle représente 86 à 95 % de la chaîne pour les encodeurs classiques, et une part bien plus faible pour VCM-RS. Économiser du débit avec VTM coûte de l'ordre de 6 à 14 mJ par bit économisé par rapport à H.264, contre environ 23 µJ pour HEVC et 46 à 56 µJ pour AV1.

**Hypothèse H (inversion de gagnant) : « soutenue », mais à lire avec prudence.** Dans 95 % des 21 cellules iso-précision (9 séquences, intervalle 0,89 à 1,0), le gagnant en débit n'est pas le gagnant en coût. La règle ne dit pas pourquoi : un encodeur plus lent mais plus économe en débit produit presque toujours une inversion. Le résultat est donc en grande partie structurel.

## Organisation du dépôt

```mermaid
flowchart LR
    subgraph Code
        S["src/<br/>moteur, analyse, figures"]
        N["notebook/<br/>orchestration Colab"]
        C["configs/<br/>grille calibrée, constantes de coût"]
        T["tests/<br/>plomberie, sans GPU"]
    end
    subgraph Documentation
        D["docs/<br/>préenregistrement, amendements,<br/>encodeurs, conformité"]
    end
    subgraph Résultats
        R["results/<br/>tableau consolidé, logs bruts,<br/>analyses, figures F1 à F13"]
    end
    N --> S
    C --> S
    S --> R
    D -. "règles écrites avant le calcul" .-> S
```

| Chemin | Contenu |
|---|---|
| `src/ecovcm8_cli.py` | point d'entrée : une phase = une commande |
| `src/ecovcm8_runs.py`, `src/ecovcm8_lib.py` | exécution des phases, détecteur, encodage, AP50 maison |
| `src/ecovcm8_analysis.py` | interpolation log-débit, BD-rate PCHIP, iso-précision, inversions de gagnant, règle H |
| `src/ecovcm8_figures.py` | figures F1 à F13 |
| `src/ecovcm8_energy.py`, `src/ecovcm8_cost.py` | mesure et modèle d'énergie, chiffrage |
| `notebook/EcoVCM_Bench_v12.ipynb` | orchestration sur Colab (généré par `build_notebook_v12.py`) |
| `configs/` | grille de réglages calibrée, constantes de coût |
| `docs/` | préenregistrement, amendements, versions et licences des encodeurs, conformité à la consigne |
| `results/` | résultats du run T12 (voir `results/README.md`) |
| `tests/` | tests locaux de la plomberie, sans GPU |

## Reproduire le run

```mermaid
flowchart TB
    P1["1. Préparer Google Drive<br/>VisDrone, archive VCM-RS, copie du dépôt"] --> P2["2. Ouvrir le notebook V12<br/>exécution GPU"]
    P2 --> P3["3. Cellule 3, GO = False<br/>poids du détecteur, chiffrage provisoire"]
    P3 --> P4["4. GO = True<br/>calibration sur 2 séquences de développement"]
    P4 --> P5["5. Exécuter tout<br/>plus de 8 h de GPU, reprise automatique"]
    P5 --> P6["6. Sorties sur Drive<br/>résultats, figures, synthèse"]
```

1. Poser sur Google Drive, dans `Mon Drive/EcoVCM_Colab/` : le dossier `VisDrone/` (VisDrone2019-VID-train), l'archive `VCM-RS-clean.tar.gz`, et le dossier `ecovcm_v12/` (copie de ce dépôt : `src/`, `configs/`, `docs/`).
2. Ouvrir `notebook/EcoVCM_Bench_v12.ipynb` dans Colab, type d'exécution **GPU**. Le notebook ne vérifie pas la présence du GPU : sans CUDA, la détection passe silencieusement sur le CPU. Lancer d'abord `import torch; print(torch.cuda.is_available())`.
3. Cellule 3 avec `GO = False` : télécharge les poids du détecteur et affiche un chiffrage **provisoire**. Ce chiffrage utilise les temps de YOLOv8n (640) : il sous-estime le coût avec YOLOv8x (1280).
4. Mettre `GO = True` et relancer la cellule 3 : calibration de la grille sur 2 séquences de développement (15 à 25 minutes), puis configuration gelée.
5. « Exécuter tout ». T12 a duré plus de 8 heures de GPU ; chaque phase est un processus séparé et reprend toute seule (point de reprise sur Drive).
6. Sorties : `EcoVCM_V12_resultats_T12.zip`, `figures_V12_T12/` et `synthese_resultats_V12_T12.md` sur Drive.

## Protocole et garde-fous

- **Séquences** : 10 séquences d'analyse du split train, choisies par une règle fixe (`docs/AMENDEMENT_V10_TRAIN10.md`) ; 2 séquences de développement, jamais analysées, pour calibrer la grille de réglages.
- **Détecteur gelé** : YOLOv8x entraîné sur VisDrone, projeté sur 6 étiquettes. La décision et ses limites sont dans `docs/AMENDEMENT_V12_DETECTEUR.md`.
- **Règles écrites avant le calcul** : `docs/PREREGISTRATION_V8.md`. Audit de conformité à la consigne : `docs/CONFORMITE_CONSIGNE.md`.
- **Réglages** : CRF pour x264 (20, 24, 28, 36), x265 (24, 32, 36, 40) et SVT-AV1 preset 8 (36, 42, 54, 63) ; paramètre `quality` pour VCM-RS (25, 30, 35, 40). Détail dans `docs/ENCODEURS.md`.
- **Énergie** : GPU mesuré par NVML ; CPU modélisé, car la lecture RAPL est impossible sous Colab. Un test de contexte (`results/d2_context_test.json`) montre que la puissance GPU au repos diffère de 17,5 W selon qu'un contexte CUDA est ouvert ou non : l'énergie nette dépend de cette référence.
- **Provenance** : empreintes SHA-256 des sorties dans `results/provenance_checksums.json` ; manifeste d'environnement dans `results/environment_manifest_v8.json`.

## Limites connues

À lire avant de citer ou de réutiliser les résultats.

- **Dix séquences de 24 images** : peu de puissance statistique. Le plus petit p du test de Wilcoxon exact est 0,002, et aucune correction pour comparaisons multiples n'est appliquée.
- **Détecteur choisi après coup** : le choix a été fait après avoir vu des résultats sans encodage sur les mêmes 10 séquences. Les poids ont été entraînés sur VisDrone-DET ; le recouvrement avec VisDrone-VID n'est pas vérifié.
- **VCM-RS n'est testé que partiellement.** Le niveau `inner_codec_only` est l'encodeur VVC (VTM) sans les outils de traitement VCM. Le niveau `combined_tools` n'a eu les poids que de `ChromaSynthesis` et `SpatialDownsampling` : 41 noms de fichiers de poids cités dans le code étaient absents. La cible de 80 % de rétention est inatteignable pour 8 séquences sur 10. Il ne faut pas lire ces résultats comme un jugement sur VCM-RS complet.
- **BD-rate calculable sur 17 cas sur 40** seulement : l'AP ne varie pas toujours de façon monotone avec le débit, ou les plages d'AP sont disjointes. Aucune moyenne de BD-rate n'est rapportée.
- **Énergie estimée**, pas mesurée : CPU modélisé (8 W par cœur, sensibilité ×0,5 et ×1,5). Les fenêtres de mesure du décodage VCM-RS sont invalides : cette énergie n'est pas fiable.
- **Validation de l'AP50** contre pycocotools faite sur une seule séquence (écart moyen par classe 0,0013, critère 0,02).
- **Résolution de travail 640 × 360** : beaucoup d'objets font moins de 16 pixels.
- **Une seule plateforme** (Colab T4). Ultralytics et PyTorch ne sont pas épinglés dans le notebook V12.
- **Données et sorties non incluses** : ni les vidéos, ni les poids, ni les flux compressés, ni le dossier `detections/` (150 Mo) ne sont dans ce dépôt ; ses empreintes sont dans `results/provenance_checksums.json`. Le fichier `calibration_report_T12.csv` est resté sur Drive.

## Licences

- Ce dépôt ne contient aucun binaire, aucun poids, aucune sortie d'encodeur.
- **Licence du code de ce dépôt : à définir par les auteures** (aucun fichier `LICENSE` pour l'instant).
- Licences des composants utilisés (x264, x265, SVT-AV1, VTM, FFmpeg) : `docs/ENCODEURS.md`. La licence de VCM-RS et celle des poids YOLOv8x VisDrone n'ont **pas** été vérifiées : à lire avant toute redistribution.
- Jeu de données VisDrone : voir les conditions d'utilisation de ses auteurs.
