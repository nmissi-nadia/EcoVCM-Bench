# Encodeurs : versions, licences et configurations exactes

Ce document répond au livrable « versions, licences et configurations exactes des encodeurs ».
Les versions ci-dessous viennent du **manifeste d'environnement du run T12** (`results/environment_manifest_v8.json`, créé le 2026-12-08, Colab T4, Linux 6.6, glibc 2.39, Python 3.13.16). Ce fichier fait foi ; les valeurs d'encodeurs sont identiques à celles du run T10.

## 1. Versions utilisées (manifeste T12)
| Encodeur | Version exacte | Paquet / source de la mesure |
|---|---|---|
| FFmpeg | 6.1.1-3ubuntu5 (gcc 13.2.0) | `ffmpeg -version` |
| x264 (H.264) | core 164 r3108 31e19f9 | chaîne `encoder` du flux ; paquet `libx264-164 2:0.164.3108+git31e19f9-1` |
| x265 (HEVC) | 3.5+1-f0c1022b6, build 199 (8/10/12 bits) | chaîne `encoder` du flux ; paquet `libx265-199 3.5-2build1` |
| SVT-AV1 (AV1) | 1.7.0+dfsg-2build1 | paquet `libsvtav1enc1d1` (la chaîne `encoder` n'a pas été retrouvée dans les 30 premiers Ko du flux) |
| VCM-RS (niveaux `inner_codec_only` et `combined_tools`) | **commit NON VÉRIFIABLE** (l'archive `VCM-RS-clean.tar.gz` ne contient pas de dépôt git) | archive fournie par les auteures ; environnement Python dédié : `results/vcmrs_pip_freeze.txt`, `results/vcmrs_env_install.json` |
| Matériel | Tesla T4 (pilote 580.82.07, 15 360 Mio), CPU Intel Xeon 2,00 GHz, 2 CPU logiques, 12,67 Go de RAM | `results/hardware.json` |
| Détecteur T12 | YOLOv8x entraîné sur VisDrone (dépôt Hugging Face `dronefreak/visdrone-yolov8x`, fichier `best.pt`) ; SHA-256 des poids : `2edaee5c0eabe2b92780e0b5fb913d572a65e3fe856368f9f1784478c3382054` (`results/detector_info.json`) ; imgsz 1280, conf 0,001, NMS 0,5 ; signature du détecteur `2c922e62` | |
| Ultralytics / PyTorch | Ultralytics 8.4.230, torch 2.14.1+cu130 (non épinglés dans le notebook V12 : ce sont les versions installées par Colab ce jour-là) ; numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, OpenCV 5.1.0 | |

## 2. Licences (vérifiées sur les sources amont le 8 déc. 2026)
| Logiciel | Licence | Remarque |
|---|---|---|
| x264 | GPL-2.0 ou ultérieure ; licence commerciale propriétaire disponible | Debian : « GPL-2+ » ; VideoLAN : GNU GPL, licence commerciale sur demande. |
| x265 | GPL v2 ; licence commerciale disponible auprès de MulticoreWare | Documentation x265 : « published under the GPLv2 license ». |
| SVT-AV1 | BSD-3-Clause-Clear **et** Alliance for Open Media Patent License 1.0 | Les deux textes s'appliquent (fichiers `LICENSE.md` et `PATENTS.md` du dépôt). |
| VTM (VVC, utilisé par VCM-RS) | BSD 3-Clause (dépôt JVET `VVCSoftware_VTM`) | Valable pour le dépôt JVET. La copie de VTM **embarquée dans VCM-RS n'a pas été relue**. |
| VCM-RS (outils MPEG VCM) | **NON LUE** | Seul un fichier de licence a été repéré : `vcmrs/EncSpatialDownsampling/models/yolov7/LICENSE.md` (le dossier du modèle YOLOv7). À lire par une personne avant toute redistribution des sources ou des flux. |
| Poids YOLOv8x VisDrone (dronefreak) | **NON VÉRIFIÉE** | AGPL possible (les modèles YOLOv8 d'Ultralytics sont, à ma connaissance, sous AGPL-3.0 : non relu). À vérifier sur la page Hugging Face du modèle. |
| FFmpeg | LGPL ou GPL selon la compilation ; une compilation qui inclut x264 et x265 est GPL (règle générale, non relue sur le paquet Ubuntu utilisé) | |

Ce dépôt ne contient aucun binaire, aucun poids, aucune sortie d'encodeur.

## 3. Configurations exactes
Source : `src/ecovcm8_config.py` (profil `B_recommended`) et `results/calibration_decision.json`.

| Encodeur FFmpeg | Réglage | Valeurs T12 (grille calibrée sur 2 séquences de développement) |
|---|---|---|
| `libx264` | `-preset medium`, `-crf` | 20, 24, 28, 36 |
| `libx265` | `-preset medium`, `-crf` | 24, 32, 36, 40 |
| `libsvtav1` | `-preset 8`, `-svtav1-params lp=2`, `-crf` | 36, 42, 54, 63 |
| VCM-RS | paramètre `quality`, niveaux `inner_codec_only` et `combined_tools` | 25, 30, 35, 40 (fixées a priori, non calibrées) |

Les valeurs de grille T12 sont dans `results/calibration_decision.json` (confirmée par `GO = True`). Le tableau de calibration détaillé du run (`calibration_report_T12.csv`) est resté sur Drive et n'est pas dans l'archive de résultats. La règle de calibration est dans `docs/AMENDEMENT_V12_DETECTEUR.md` (rétention d'AP50 la plus proche de 95 / 90 / 80 / 50 %).

Protocole commun : 24 images par séquence, 640×360, 10 séquences d'analyse + 2 séquences de développement (VisDrone-VID, split train), détecteur gelé (conf 0,001, NMS 0,5, max 300 détections), AP50 calculé par le code du dépôt.

Pour VCM-RS (`results/vcmrs_audit.json`, `results/dependencies_weights.json`) : audit des poids = 41 noms de fichiers de poids cités dans le code et absents au moment du run (aucun poids trouvé présent dans l'audit). Les poids fournis couvrent `ChromaSynthesis` et `SpatialDownsampling` (plus YOLOv7) : le niveau `combined_tools` est limité à ces deux outils ; l'installation des `requirements` de VCM-RS a échoué sur `pyzmq==18.1.0` et sur l'installation éditable du paquet (`results/vcmrs_env_install.json`), mais `import vcmrs`, `vcmrs.encoder` et `vcmrs.decoder` ont fonctionné et les tests de fumée sont passés (`results/vcmrs_smoke.json`). Ce niveau n'est **pas** « VCM-RS complet ». À écrire dans l'article.
