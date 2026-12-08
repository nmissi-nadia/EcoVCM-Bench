# Encodeurs : versions, licences et configurations exactes

Ce document répond au livrable « versions, licences et configurations exactes des encodeurs ».
Les versions ci-dessous viennent du **manifeste d'environnement du run T10** (`environment_manifest_v8.json`, Colab T4, Ubuntu).
Le run T12 écrit son propre manifeste (phase `provenance`, fichier `results/environment_manifest_v8.json`) : **ce fichier fait foi pour T12** et doit remplacer ce tableau avant publication.

## 1. Versions utilisées (manifeste T10)
| Encodeur | Version exacte | Paquet / source de la mesure |
|---|---|---|
| FFmpeg | 6.1.1-3ubuntu5 (gcc 13.2.0) | `ffmpeg -version` |
| x264 (H.264) | core 164 r3108 31e19f9 | chaîne `encoder` du flux ; paquet `libx264-164 2:0.164.3108+git31e19f9-1` |
| x265 (HEVC) | 3.5+1-f0c1022b6, build 199 (8/10/12 bits) | chaîne `encoder` du flux ; paquet `libx265-199 3.5-2build1` |
| SVT-AV1 (AV1) | 1.7.0+dfsg-2build1 | paquet `libsvtav1enc1d1` (la chaîne `encoder` n'a pas été retrouvée dans les 30 premiers Ko du flux) |
| VCM-RS (niveaux `inner_codec_only` et `combined_tools`) | **commit NON VÉRIFIABLE** (l'archive `VCM-RS-clean.tar.gz` ne contient pas de dépôt git) | archive fournie par les auteures |
| Détecteur T12 | YOLOv8x entraîné sur VisDrone (dépôt Hugging Face `dronefreak/visdrone-yolov8x`, fichier `best.pt`) ; SHA-256 des poids enregistré dans `detector_info.json` du run | |
| Ultralytics | **non épinglé dans le notebook V12** (T10 : 8.4.227) ; la version réelle est écrite dans le manifeste du run | |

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
Source : `src/ecovcm8_config.py` (profil `B_recommended`) et la décision de calibration écrite par le notebook (`results/calibration_decision.json`).

| Encodeur FFmpeg | Réglage | Valeurs T12 (grille calibrée sur 2 séquences de développement) |
|---|---|---|
| `libx264` | `-preset medium`, `-crf` | 20, 24, 28, 36 |
| `libx265` | `-preset medium`, `-crf` | 24, 32, 36, 40 |
| `libsvtav1` | `-preset 8`, `-svtav1-params lp=2`, `-crf` | 36, 42, 54, 63 |
| VCM-RS | paramètre `quality`, niveaux `inner_codec_only` et `combined_tools` | 25, 30, 35, 40 (fixées a priori, non calibrées) |

Les valeurs de grille T12 viennent de la sortie de la cellule 3 du notebook exécuté (« Grille T12 »). La règle de calibration est dans `docs/AMENDEMENT_V12_DETECTEUR.md` (rétention d'AP50 la plus proche de 95 / 90 / 80 / 50 %).

Protocole commun : 24 images par séquence, 640×360, 10 séquences d'analyse + 2 séquences de développement (VisDrone-VID, split train), détecteur gelé (conf 0,001, NMS 0,5, max 300 détections), AP50 calculé par le code du dépôt.

Pour VCM-RS, les poids manquants sont listés par le notebook (audit des poids) : 5 présents et 49 cités mais absents au moment du run ; seuls les outils `ChromaSynthesis` et `SpatialDownsampling` (plus YOLOv7) étaient disponibles pour le niveau `combined_tools`. À écrire dans l'article.
