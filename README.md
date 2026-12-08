# EcoVCM-Bench

Comparaison d'encodeurs **ouverts** (H.264 x264, HEVC x265, AV1 SVT-AV1) et de **VCM-RS** (logiciel de référence MPEG VCM, niveaux `inner_codec_only` et `combined_tools`) pour la détection d'objets sur vidéo de drone (VisDrone-VID), sur Google Colab (GPU T4).
On mesure la précision machine (AP50), le débit, le temps et l'énergie de la chaîne complète (encodage + décodage + détection) avec un détecteur gelé.

Auteures : Nadia Nmissi ([nmissi-nadia](https://github.com/nmissi-nadia)), Siham Elkhassal ([siham-elkhassal](https://github.com/siham-elkhassal)). Encadrant : Othmane Alaoui Fdili. Affiliation : LAPSSII / ESTS / Université Cadi Ayyad.

Ce dépôt contient **uniquement la version finale (V12, run « T12 »)**. Les versions précédentes ne sont pas dans l'arbre de travail.

## Livrables techniques → fichiers
| Livrable | Où |
|---|---|
| Scripts communs de lancement et d'évaluation | `src/ecovcm8_cli.py` (une phase = une commande), `src/ecovcm8_runs.py`, `src/ecovcm8_lib.py` (AP50 maison, détecteur, encodage), `notebook/EcoVCM_Bench_v12.ipynb` (orchestration sur Colab) |
| Versions, licences et configurations exactes des encodeurs | `docs/ENCODEURS.md` ; configuration : `src/ecovcm8_config.py` et `configs/` ; manifeste d'environnement du run : `results/environment_manifest_v8.json` (produit par le notebook) |
| Logs bruts et tableau expérimental consolidé | `results/` (voir `results/README.md`) : run T12 terminé le 2026-12-08, sans le dossier `detections/` (150 Mo) |
| Scripts d'interpolation, de comparaison et de génération des figures | `src/ecovcm8_analysis.py` (interpolation log-débit, BD-rate PCHIP, iso-précision, inversions de gagnant, règle H), `src/ecovcm8_figures.py` (figures F1 à F13) |
| README de reproduction | ce fichier |

## Reproduire (Colab, GPU)
1. Poser sur Google Drive, dans `Mon Drive/EcoVCM_Colab/` : le dossier `VisDrone/` (VisDrone2019-VID-train), l'archive `VCM-RS-clean.tar.gz`, et le dossier `ecovcm_v12/` (copie de ce dépôt : `src/`, `configs/`, `docs/`).
2. Ouvrir `notebook/EcoVCM_Bench_v12.ipynb` dans Colab, type d'exécution **GPU**. Le notebook V12 ne vérifie **pas** la présence du GPU (sans CUDA, la détection passe silencieusement sur CPU) : lancer d'abord `import torch; print(torch.cuda.is_available())`.
3. Cellule 3 avec `GO = False` : télécharge les poids du détecteur et affiche un chiffrage **provisoire**.
4. Mettre `GO = True` (accord du groupe) et relancer la cellule 3 : calibration de la grille sur 2 séquences de développement (≈ 15 à 25 min), puis configuration gelée.
5. « Exécuter tout ». Durée de T12 : plus de 8 h de GPU ; chaque phase est un processus séparé et reprend toute seule (point de reprise sur Drive).
6. Sorties : `EcoVCM_V12_resultats_T12.zip`, `figures_V12_T12/`, `synthese_resultats_V12_T12.md` sur Drive.

Le chiffrage de la cellule 3 utilise les temps de YOLOv8n (640) : il **sous-estime** le coût avec YOLOv8x (1280).

## Tests locaux (sans GPU, données synthétiques, détecteur factice)
```
python3 tests/test_selection.py
python3 tests/test_dev_split.py
python3 tests/test_ccheck.py
python3 tests/test_energy.py
python3 tests/test_v11_extension.py
python3 tests/test_e2e_synthetic.py
python3 tests/test_notebook_v12.py
```
Ces tests vérifient la plomberie (phases, garde-fous, reprise), **pas** la science, ni le vrai détecteur, ni VCM-RS réel, ni Colab.

## Protocole
- 10 séquences d'analyse du split train, choisies par une règle fixe (`docs/AMENDEMENT_V10_TRAIN10.md`) ; 2 séquences de développement (jamais analysées) pour la calibration.
- Détecteur gelé : YOLOv8x entraîné sur VisDrone, imgsz 1280, projeté sur 6 étiquettes (person, bicycle, car, truck, bus, motorcycle) ; décision et limites : `docs/AMENDEMENT_V12_DETECTEUR.md`.
- Règles écrites avant le calcul : `docs/PREREGISTRATION_V8.md` ; audit de conformité à la consigne : `docs/CONFORMITE_CONSIGNE.md`.
- Énergie : GPU mesuré (NVML) ; CPU **modélisé** (RAPL illisible sous Colab).

## Limites connues
- Choix du détecteur fait après avoir vu les résultats sans encodage des mêmes 10 séquences (post hoc).
- Poids entraînés sur VisDrone-DET ; recouvrement avec VisDrone-VID non vérifié ; licence des poids non vérifiée.
- Résolution de travail 640×360 : beaucoup d'objets font moins de 16 px.
- Une seule plateforme (Colab T4). Ultralytics non épinglé dans le notebook V12.
- Licence de VCM-RS non lue ; commit de VCM-RS non vérifiable.
- Aucun fichier `LICENSE` pour le code de ce dépôt : à choisir par les auteures.
