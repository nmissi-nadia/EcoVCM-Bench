# EcoVCM-Bench V8 — Règles écrites AVANT calcul (pré-inscription)

Date de rédaction : 3 décembre 2026 (avant toute exécution V8). Auteurs du projet : Nadia Nmissi, Siham Elkhassal. Encadrant : Othmane Alaoui Fdili.
Statut : **PROPOSITION, à valider par le groupe et l'encadrant avant la première campagne.** Toute modification ultérieure est un **amendement daté** (§11), jamais une réécriture.
Légende : MESURÉ = lu sur un compteur ou un chronomètre ; MODÉLISÉ / ESTIMÉ = calculé avec un modèle ou une hypothèse ; SUPPOSÉ = pas encore vérifié.

## 1. Question et hypothèse

**Question.** Quel encodeur offre le meilleur compromis entre précision machine (AP50), débit et énergie, et cette préférence dépend-elle du contenu, du point de fonctionnement et de la plateforme ?

**Hypothèse testée (H).** L'encodeur préféré en « débit–précision » peut devenir moins favorable quand on intègre le temps et l'énergie de toute la chaîne (encodage + décodage + détection).

**Reformulation falsifiable.** Pour un même budget de débit commun à deux encodeurs, le gagnant « précision maximale » est **différent** du gagnant « coût minimal » (temps ou énergie) sur une part de cellules (séquence × budget) dont l'intervalle de confiance à 95 % (bootstrap sur les séquences) **exclut 0**.

**Règle de décision, écrite avant calcul.**
- H est **soutenue** si, pour au moins une des définitions de coût suivantes — `time_codec_ms_img`, `time_total_ms_img`, `e_codec_j_img`, `e_total_j_img` — la borne basse de l'IC95 % de la part d'inversions est > 0, **et** si ce résultat reste vrai pour le modèle CPU ×0,5 et ×1,5 (§5) pour les définitions d'énergie.
- H est **non soutenue** si toutes les bornes basses sont ≤ 0. Ce résultat négatif est publié tel quel.
- H est **inconclusive** si moins de 4 séquences fournissent des cellules valides (aucune extrapolation n'est faite pour en créer).
- Un résultat obtenu **seulement** sous une définition de coût est présenté comme tel, jamais comme un résultat général.

## 2. Unité statistique, échantillon, honnêteté sur l'exposition

- Unité = **la séquence** (n = 7 : uav0000268_05773_v, uav0000182_00000_v, uav0000086_00000_v, uav0000305_00000_v, uav0000117_02622_v, uav0000339_00001_v, uav0000137_00458_v). Les images d'une séquence ne sont pas indépendantes ; aucun intervalle n'est calculé sur les images.
- Les 7 séquences et leurs résultats V7 ont **déjà été vus** par les auteurs. L'analyse V8 est donc **confirmatoire seulement pour la règle de décision ci-dessus (écrite avant V8)** ; tout le reste (corrélations avec le contenu, choix de définitions alternatives) est **exploratoire**. Limite à écrire dans l'article.
- Les grilles candidates sont calibrées sur des séquences de **développement hors des 7** (profil `calibration_dev`, présence NON VÉRIFIÉE). Aucun paramètre n'est choisi sur les 7 séquences d'analyse.
- Fenêtre : 24 images consécutives par séquence, ≤ 640 px de côté, 30 i/s, pas de GOP imposé (défaut de l'encodeur), 2 threads. Empreinte de protocole V8 = `aac2a7de` (sans la grille de codecs) ; identique au protocole V7 dont l'empreinte (protocole + grille) était `383c0e54`, reproduite par `legacy_v7_hash`.

## 3. Tâche, détecteur, métrique (identiques pour tous les encodeurs)

- Détecteur gelé : YOLOv8n COCO (poids `yolov8n.pt`), imgsz 640, conf 0,001, NMS 0,5, max_det 300, mode de classes `coco`. Une seule signature de détecteur par campagne (contrôle automatique : `validation_protocol.csv`).
- Précision = **AP50 « all-points »** maison (régions ignorées IoA ≥ 0,5, appariement par IoU maximal), contre la vérité terrain VisDrone-VID mise à l'échelle. Le périmètre est « approximatif VisDrone » (classes mappables) — pas l'AP officielle VisDrone.
- **Validation de la métrique** (avant interprétation) : AP50 maison vs `pycocotools` sur une séquence. **Critère proposé : écart absolu moyen par classe ≤ 0,02** (à valider par le groupe). Au-delà : documenter la différence de définition (interpolation 101 points vs all-points ; appariement), sans changer la métrique après coup.
- Référence de précision par séquence : AP50 sur la **source commune yuv420p** (non compressée) ; rétention = AP50 / AP50_source. Séquences à AP50_source < 0,10 (3 sur 7 en V7 : 0,057 ; 0,084 ; 0,095) : la rétention y est **bruitée** ; elles sont conservées, signalées, et une analyse de sensibilité sans elles est produite.

## 4. Encodeurs, grilles, débit

- Encodeurs conventionnels (FFmpeg `libx264`, `libx265`, `libsvtav1`) : paramètre natif propre à chacun (CRF), preset fixé. **Aucune équivalence CRF/QP/preset n'est supposée.**
- VCM-RS (logiciel de référence MPEG VCM, mis en œuvre en configuration `inner_codec_only` = VTM seul, et `combined_tools` = 3 outils actifs) : paramètre `--quality` (QP). « VCM-RS » est une **implémentation du logiciel de référence**, pas « le standard VCM » ; le code appelé est celui de l'archive fournie (commit NON VÉRIFIABLE si absent).
- Désignation normative : VCM = ISO/IEC 23888-2 (stade DIS d'après la page ISO) ; ISO/IEC 23090-16 est le logiciel de référence de VVC. (La référence exacte du dépôt VCM-RS est NON VÉRIFIÉE.)
- **Débit principal = charge utile du flux** (octets du flux élémentaire ; pour l'AV1, somme des tailles de trames IVF sans en-têtes). Le débit « conteneur » est enregistré à côté. Pour VCM-RS : somme de **tous** les fichiers du dossier bitstream (toutes les données nécessaires au décodage sont comptées). Périmètre à décrire dans l'article, par pipeline.
- **Grilles.** Profil A : grilles V7 inchangées (H264/HEVC CRF {36,40,44,48,51}, AV1 CRF {54,58,63}, VCM-RS QP {40}). Profil B : grilles **candidates** (H264/HEVC CRF {24,28,…,48,51}, AV1 CRF {40,46,50,54,58,63}, VCM-RS QP {30,35,40,45}) — **à calibrer** :
  - règle de calibration (écrite avant calcul) : sur les séquences de développement, avec la grille large de `calibration_dev`, retenir pour chaque codec (i) la plus petite valeur de CRF dont la rétention médiane atteint ≥ 0,95 ou, à défaut, la plus petite valeur testée ; (ii) la valeur maximale utile (51 pour H264/HEVC, 63 pour AV1) ; (iii) au plus 8 valeurs (6 pour l'AV1), pas ≤ 4 CRF ; (iv) pour VCM-RS, des QP dont la plage de débit recouvre au moins la plage commune des baselines. La décision est écrite dans `results/calibration_decision.json` avec `validated_by_group: true` ; sinon la campagne B est bloquée par le code (`check_ready_for_campaign`).

## 5. Énergie : ce qui est mesuré, modélisé, estimé

| Composant | Statut | Méthode |
|---|---|---|
| GPU (carte entière) | **MESURÉ** | compteur d'énergie NVML, brut moins puissance de repos × durée |
| CPU | **MODÉLISÉ** | secondes-CPU MESURÉES (getrusage, user+system) × 8 W par cœur (paramètre) ; sensibilité ×0,5 et ×1,5 ; RAPL absent sous Colab (si une 2ᵉ plateforme l'expose : MESURÉ, à décrire à part) |
| RAM | non incluse | CodeCarbon la modélise par une constante. Part dans l'énergie nette V7 (ESTIMÉE par CodeCarbon, calculée sur `stage_*.jsonl`) : encodage médiane 3,7 % (max 10,3 %), décodage médiane 12 % (max 16,5 %), détection médiane 0,7 % (max 1,6 %). Exclue de l'énergie principale ; **à déclarer comme limite** (non négligeable au décodage) |
| Total | **ESTIMÉ** | GPU net mesuré + CPU modélisé ; aucune énergie système totale n'existe sous Colab |

- Repos mesuré **par état du GPU** : « nocuda » (aucun contexte CUDA dans le processus) et « cuda » (détecteur chargé), 30 s ; re-mesuré toutes les 10 min (10 s) et en fin de phase pour contrôler la dérive.
- Les étapes codec sont exécutées dans des processus **sans contexte CUDA** (contrôle automatique `cuda_ctx_in_main`).
- Chaque mesure d'étape = **fenêtre ≥ 10 s** (codec) ou ≥ 5 s (détection) par rejeu adaptatif de la même opération, énergie et durée ramenées à une opération. Échantillons NVML bruts archivés.
- **Critère de correction de B1 (écrit avant calcul)** : pour un encodeur CPU (FFmpeg), la **puissance GPU nette médiane** pendant l'encodage doit être **< 2 W**. Le test D2 (≈ 4 min, à autoriser) isole l'effet du contexte CUDA. Si le critère n'est pas atteint, l'énergie GPU nette n'est **pas** attribuée aux encodeurs et l'article n'utilise que le temps et l'énergie CPU modélisée ; B1 reste une limite déclarée.
- Qualité des fenêtres : ≥ 95 % des fenêtres atteignent le minimum demandé (sinon signalé). Répétabilité : coefficient de variation de la durée entre répétitions (3 répétitions sur 3 séquences) ; **seuil proposé 10 %** (à valider) ; au-delà, l'énergie de ce codec est déclarée non résolue.
- Aucune énergie n'est inventée : une valeur absente reste NaN et le statut (`m_status`) le dit.

## 6. Comparaisons (dans cet ordre de priorité)

1. **Iso-débit (analyse principale)** : 5 budgets log-espacés dans l'intersection des plages de débit des deux encodeurs comparés, par séquence ; interpolation linéaire en log-débit ; **aucune extrapolation** (séquence sans intersection = absente, comptée).
2. **Iso-précision** : débit/temps/énergie minimaux pour atteindre 80 %, 90 %, 95 % de l'AP50 source ; statuts `ok / inatteignable / sous_plage / moins_de_2_points` rapportés, jamais remplis.
3. **BD-rate sur AP50** : seulement si ≥ 4 points par courbe, AP strictement croissante avec le débit, plage d'AP commune non vide ; interpolation PCHIP de log-débit en fonction de l'AP (convention BD) ; sensibilité linéaire-log. Sinon NaN avec la raison.
4. **Pareto par séquence** (AP, débit, temps ou énergie) : fréquence de non-dominance par configuration.
5. **Inversions de gagnant** (définition en §1), par définition de coût et par sensibilité CPU.
6. **Contenu** (exploratoire) : ρ de Spearman entre descripteurs (taille d'objets à la résolution de travail, densité, flot optique) et rétention, n = 7 ; p non corrigées ; **|ρ| ≥ 0,79 pour p < 0,05** ; jamais présenté comme causal.

Statistiques : bootstrap percentile sur les séquences (B = 10 000, graine 2026, IC 95 %) ; test de Wilcoxon exact apparié sur les différences par séquence ; avec n = 7 la plus petite p bilatérale possible est 2/2⁷ = 0,0156 ; pas de test si n < 5. Aucune correction de comparaisons multiples n'est appliquée : on rapporte des **tailles d'effet et des IC**, pas des « significatifs ».

## 7. Répétitions et déterminisme

Répétitions de baseline : 3 passes indépendantes sur 3 séquences (ordre des tâches mélangé avec une graine fixe pour ne pas confondre codec et dérive thermique) ; 1 passe sur les autres. VCM-RS : 3 passes sur 3 séquences (1 QP). Le flux de la répétition 1 sert de référence ; les répétitions suivantes testent le **déterminisme** (empreinte SHA-256 du flux). Détection et décodage d'images : une fois par configuration. Les données brutes par répétition sont conservées ; les médianes viennent **en plus**.

## 8. Critères d'acceptation par module (statuts de la mission)

| Module | Critère | Statut visé |
|---|---|---|
| Hash/identifiants | `legacy_v7_hash` reproduit 383c0e54 ; ids uniques | CORRIGÉ ET TESTÉ (fait en local) |
| Débit AV1 (charge utile) | charge utile < conteneur sur 100 % des IVF ; parseur testé | CORRIGÉ ET TESTÉ (local) |
| Énergie | B1 : net GPU médian < 2 W (D2 puis campagne) | NON VÉRIFIÉ jusqu'à D2 |
| Fenêtres | ≥ 95 % des fenêtres ≥ minimum | à mesurer |
| AP50 | écart ≤ 0,02 vs pycocotools (1 séquence) | NON VÉRIFIÉ |
| Reproduction V7 | sur le profil A : AP50 identique à V7 à ≤ 0,01 sur les points communs ; sinon écart à expliquer (versions) | NON VÉRIFIÉ |
| Reprise | relance sans tâche refaite (test local OK) ; reprise après coupure Colab réelle | local : CORRIGÉ ET TESTÉ ; Colab : NON VÉRIFIÉ |
| Tout le pipeline | test synthétique de bout en bout (plomberie seulement) | CORRIGÉ ET TESTÉ ; **jamais « 100 % »** |
| VCM-RS | smoke test réel sur Colab (installation, poids, VTM) | NON VÉRIFIÉ |

« VALIDÉ SCIENTIFIQUEMENT » n'est attribué qu'après exécution sur Colab ET relecture des résultats par le groupe.

## 9. Licences et diffusion

Licences de VCM-RS, des poids (YOLOv8 : AGPL-3.0, à relire), de VisDrone (usage de recherche) : **NON LUES** par les assistants ; à lire par une personne avant toute redistribution de sources, de flux ou d'images. Le dépôt ne contient ni images VisDrone ni flux.

## 10. Ce que l'article ne dira pas

Pas de « premier au monde » ; pas de garantie de publication dans un journal de rang Q1 ; pas de généralisation à d'autres détecteurs (un seul détecteur léger, YOLOv8n) ni à d'autres plateformes (une seule machine, Colab T4) ; pas d'énergie « système » ; VCM-RS ≠ « le standard VCM ».

## 11. Journal des amendements

| Date | Amendement | Raison | Validé par |
|---|---|---|---|
| — | (aucun à ce jour) | | |

---
## Amendement V9 — 5 décembre 2026 (daté, ajouté APRÈS l'exécution du profil B ; le texte ci-dessus n'est pas modifié)
Pourquoi cet amendement : l'exécution du profil B a eu lieu **sans calibration validée** (le blocage n'était qu'un message ; défaut du code, corrigé). Ce qui suit est écrit avant toute lecture des résultats de calibration.
1. **Séquences de développement** : 2 séquences du split `VisDrone2019-VID-train`, choisies par une règle fixe (positions 25 % et 75 % dans l'ordre croissant de densité d'objets, ties triés par nom). `test-dev` reste intact. Aucune séquence d'analyse n'est utilisée.
2. **Règle de calibration** : celle du §4 ci-dessus, appliquée **sous deux lectures** (littérale : plus petite valeur testée atteignant ≥ 0,95 ; alternative : plus grande valeur atteignant encore ≥ 0,95) car l'écriture d'origine est ambiguë. Le groupe choisit la variante ; le choix est tracé dans `calibration_decision.json` (`variante`).
3. **Reprise après campagne déjà faite** : la configuration gelée n'est pas modifiée ; la grille utilisée est comparée à la grille décidée et l'écart éventuel est enregistré comme **limite à déclarer**. Aucune donnée n'est supprimée ni refaite sans décision du groupe.
4. **Décision sur H** : appliquée mécaniquement par le code (`decision_H.json`), y compris la sensibilité CPU ×0,5 / ×1,5 (qui n'était pas calculée dans la première exécution : limite de cette exécution).
5. **Limite connue de la règle H** : un encodeur qui économise du débit mais coûte beaucoup de temps produit presque toujours une « inversion » ; la règle n'explique pas pourquoi. À écrire dans l'article.
6. **Libération de session** : dernière cellule, seulement si le checkpoint et l'archive de résultats existent sur Drive.
