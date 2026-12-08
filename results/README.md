# Résultats du run T12 (version finale)

Run exécuté le 2026-12-08 sur Colab (GPU Tesla T4), protocole `aac2a7de`, détecteur YOLOv8x VisDrone (signature `2c922e62`).
Archive d'origine : `EcoVCM_V12_resultats_T12.zip` (Drive). Tous les fichiers sont tels que le notebook les a écrits, sauf **`detections/`** (150 Mo : une sortie de détection par configuration), qui n'est pas dans ce dépôt ; ses empreintes SHA-256 sont dans `provenance_checksums.json`.

## Livrable « logs bruts et tableau expérimental consolidé »
| Contenu | Fichiers |
|---|---|
| Tableau consolidé (200 configurations = 10 séquences × 20 réglages) | `benchmark_v8.csv` |
| Une ligne par répétition (440 lignes) | `runs_by_rep.csv` |
| Logs bruts par étape | `stage_encode.jsonl`, `stage_decode.jsonl`, `stage_detect.jsonl`, `stage_reference.jsonl`, `stage_quality.jsonl`, `stage_timing_repeat.jsonl`, `phase_log.jsonl`, `logs/` |
| Échantillons bruts d'énergie / puissance | `raw_energy_samples_*.jsonl`, `idle_log.jsonl` |
| Provenance et configuration | `environment_manifest_v8.json`, `hardware.json`, `detector_info.json`, `calibration_decision.json`, `provenance_checksums.json`, `vcmrs_*`, `dependencies_weights.json` |
| Contrôles | `validation_protocol.csv`, `validation_ap50_pycocotools.json`, `b1_check.csv`, `determinism.csv`, `window_quality.csv`, `codecarbon_check.*` |
| Analyses | `bd_rate.csv`, `iso_precision*.csv`, `pairwise_*.csv`, `winner_flips_summary.csv`, `pareto_*.csv`, `preference_conditions.csv`, `decision_H.json`, `synthese_resultats.md` |
| Figures F1 à F13 (PNG + CSV des données tracées) | `figures/` |

Le fichier de calibration détaillé `calibration_report_T12.csv` est resté sur Drive (il n'est pas dans l'archive).

## À lire avant d'utiliser ces résultats
Chaque point ci-dessous est lu dans les sorties du run ; aucun n'est une interprétation causale.
- **Précision source** : AP50 médian 0,469 (min 0,312, max 0,649) sur les 10 séquences (`figures/F12_ap50_source_par_sequence.csv`). AP50 maison contre pycocotools : 0,4365 contre 0,4375 (`validation_ap50_pycocotools.json`).
- **BD-rate** : calculable sur 17 cases sur 40 seulement. Pour les 23 autres, l'AP ne varie pas de façon monotone avec le débit ou les plages d'AP sont disjointes (`bd_rate.csv`, colonne `statut`). Quatre séquences (126, 145, 239, 289) n'ont aucun BD-rate. Aucune moyenne de BD-rate n'est donc rapportée.
- **`VCMRS-VTM`** (`inner_codec_only`) est l'encodeur VVC (VTM) à l'intérieur de VCM-RS, sans les outils de traitement VCM.
- **`VCMRS-combined`** (`combined_tools`) n'a eu les poids que des outils `ChromaSynthesis` et `SpatialDownsampling` : 41 noms de fichiers de poids cités dans le code étaient absents (`vcmrs_audit.json`, `dependencies_weights.json`). Cible d'AP de 80 % inatteignable pour 8 séquences sur 10.
- **Énergie** : GPU mesuré (NVML) ; CPU modélisé (8 W par cœur, sensibilité ×0,5 et ×1,5), car RAPL est illisible sous Colab. Fenêtres de mesure valides au décodage VCM-RS : 0/40 (VTM) et 0,70 (combined) (`window_quality.csv`) : l'énergie de décodage de VCM-RS n'est pas fiable.
- **Décision sur H** (`decision_H.json`) : « soutenue » (inversion de gagnant dans 95 % des cellules iso-précision, 21 cellules, 9 séquences). La règle ne dit pas pourquoi : un encodeur plus lent mais plus économe en débit produit presque toujours une inversion.
- 10 séquences, 24 images chacune, une plateforme (Colab T4), un détecteur choisi après coup.
