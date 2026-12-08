# Amendement V10-B — 10 séquences NOUVELLES du split train (daté du 5 décembre 2026, écrit AVANT tout calcul)

**Statut : proposé par l'équipe étudiante ; à confirmer par l'encadrant. Ne modifie ni `PREREGISTRATION_V8.md`, ni les résultats V9 (7 séquences de val, RUN_TAG « A »).**

## Pourquoi
Les 7 séquences de val (tout le split val de VisDrone-VID) ont été vues en V7 ; 7 est peu pour une revue Q1. On ajoute **10 séquences jamais vues**, toutes du split `VisDrone2019-VID-train` (56 séquences selon la littérature ; à compter sur le Drive).
Les analyses restent séparées : **V9 = jeu 1 (val, 7)**, **T10 = jeu 2 (train, 10, jamais vu)**. Pas de fusion des deux dans l'analyse principale (grilles de CRF différentes, voir plus bas).

## Règle de sélection (fixe, sans aléa, sans consulter aucun résultat)
1. Split : dossier exact `VisDrone2019-VID-train`.
2. Éligibles : annotation présente, ≥ 24 images dans la fenêtre (FRAMES_PER_SEQ = 24, START_OFFSET = 0, FRAME_STEP = 1), au moins une boîte valide, **hors** les 2 séquences de développement de V9 (`uav0000273_00001_v`, `uav0000352_05980_v`).
3. Tri par (boîtes valides par image sur la fenêtre, nom) ; découpe en 10 groupes de tailles égales (`numpy.array_split`) ; on prend l'élément **médian** de chaque groupe.
4. La liste obtenue est écrite sur Drive (`selection_sequences_<RUN_TAG>.json`) avant tout encodage et relue telle quelle à la reprise.
Code : `ecovcm8_lib.select_density_bins` ; test : `tests/test_selection.py`.

## Grille : 4 valeurs par codec, règle fixe sur le tableau de développement (écrite AVANT le run)
Demande du groupe (5 décembre 2026, soir) : 4 valeurs par codec, 3 répétitions partout, temps Colab Pro disponible. Le tableau de calibration utilisé est celui des **2 séquences de développement** de V9 (`configs/calibration_dev_table_V9.csv`, copie de `calibration_report.csv`). **Aucune séquence d'analyse n'est lue pour choisir la grille.**
**Règle** (`ecovcm8_lib.grid_from_dev_table`) : pour chaque codec et pour chaque cible de rétention d'AP50 dans (0,95 ; 0,90 ; 0,80 ; 0,50), on prend, parmi les valeurs de CRF mesurées sur le développement, celle dont la rétention est la plus proche de la cible ; une valeur déjà prise est exclue ; en cas d'égalité, le CRF le plus élevé. Les 4 valeurs sont triées.
**Résultat** (le notebook vérifie par une assertion que la règle redonne exactement ces listes) : H.264 CRF {28, 32, 40, 44} ; HEVC CRF {28, 32, 36, 44} ; AV1 (SVT, preset 8) CRF {48, 54, 58, 63} ; VCM-RS qualités {30, 35, 40, 45} (a priori, non calibrées).
**Pourquoi 4** : le BD-rate exige ≥ 4 points par courbe (`bdrate_min_points = 4`) ; les cibles d'iso-précision (0,80 / 0,90 / 0,95) doivent être encadrées par des points mesurés. **Zone de recouvrement avec VCM-RS (VTM)** : en V9, VCM-RS-VTM couvre environ 40–320 kb/s (médiane par qualité : 318, 165, 80, 43 kb/s) ; les valeurs choisies correspondent, d'après les médianes V9 aux CRF identiques ou voisins, à environ 80–530 kb/s, donc la comparaison à débit comparable est possible dans cette zone.
**Limites déclarées** : (1) la calibration repose sur 2 séquences, le tableau est bruité et non monotone (H.264 : rétention 0,74 à CRF 36 et 0,77 à CRF 40) ; (2) il n'y a plus de point de très haute qualité (H.264/HEVC CRF < 28, AV1 CRF < 48) : la « rétention maximale » et la cible 0,95 seront plus souvent inatteignables qu'en V9, et le résultat est alors rapporté tel quel (« cible inatteignable », pas d'extrapolation) ; (3) VCM-RS combiné (rétention max ≈ 0,67 en V9) n'atteint aucune cible 0,80–0,95 : la comparaison de précision à précision égale avec lui reste impossible, seule la comparaison à débit comparable est faite ; (4) ces choix ne sont pas ceux de la décision V9 validée par le groupe (20…51 / AV1 30…63) ni de la grille réellement exécutée en V9 : **changement à faire confirmer par l'encadrant**.

## Répétitions
**3 répétitions (1 + 2) sur les 10 séquences** pour les baselines, et 3 répétitions VCM-RS sur les 10 séquences (une qualité, `TIMING_SEQS = 10`). L'AP50 est déterministe ; les répétitions servent aux intervalles de temps et d'énergie. Les répétitions sont écrites dans `runs_by_rep.csv` (fichier déjà produit par le code en V9).

## Protocole inchangé
Même pipeline, même détecteur (YOLOv8n COCO figé, imgsz 640, conf 0,001, NMS 0,5), même AP50, même énergie (GPU mesuré NVML net par état, CPU modélisé 8 W/cœur, ×0,5/×1,5, total ESTIMÉ), mêmes fenêtres, 2 threads, 24 images, mêmes règles d'analyse et même règle H (`decision_H.json`).
CodeCarbon : non utilisé dans le run principal (contrôle secondaire séparé, `AMENDEMENT_V10_CODECARBON.md`).

## Ce qui est analysé et comment c'est présenté
- Analyse principale confirmatoire pour la **règle H** : jeu 2 (T10), règle écrite avant V8, appliquée sans modification.
- Jeu 1 (V9) est rapporté à côté, comme réplication d'un jeu déjà vu (exploratoire). On compare : verdict H par définition, part d'inversions de gagnant. Aucun seuil de « concordance » n'est fixé ; on décrit, on ne tranche pas.
- Résultats négatifs conservés. Rien n'est choisi sur le jeu 2.

## Limites à déclarer
- 10 séquences restent peu ; intervalles de confiance par bootstrap sur les séquences (unité = la séquence).
- Une seule plateforme (Colab T4), CPU ESTIMÉ, une seule résolution de travail (≤ 640 px), 24 images par séquence.
- Si la campagne est interrompue : l'analyse porte sur les séquences réellement complètes, et le nombre exact est dit.
- Coût estimé (estimateur du code, SUPPOSÉ) : 120 configurations baseline (360 tâches d'encodage avec répétitions) ≈ 2,6 h + 120 exécutions VCM-RS ≈ 3,2 h = ≈ 5,8 h de T4, plus ≈ 25 min d'installation VCM-RS ; au moins 2 sessions Colab. Colab Pro : pas de coût supplémentaire déclaré par le groupe ; quotas de calcul NON VÉRIFIÉS.
