# Amendement V12 — changement de détecteur et recalibration de la grille (run T12)

Statut : proposé par Nadia Nmissi ; à valider par le groupe et l'encadrant avant le run. Écrit AVANT le run T12.

## 1. Ce qui change, ce qui ne change pas
Change : (a) le détecteur gelé (YOLOv8x entraîné sur VisDrone-DET, imgsz 1280, au lieu de YOLOv8n COCO 640) ; (b) la grille de qualité, recalibrée avec ce détecteur ; (c) les qualités VCM-RS fixées a priori à 25, 30, 35, 40 ; (d) trois figures ajoutées (F11 précision par réglage, F12 AP50 source par séquence, F13 énergie par étape).
Ne change pas : les 10 séquences de T10 (fichier de sélection relu), les encodeurs et leurs versions, 24 images par séquence, 640×360, AP50 maison, les 6 étiquettes (person, bicycle, car, truck, bus, motorcycle ; les classes VisDrone van, tricycle, awning-tricycle, others restent des zones ignorées), énergie (GPU mesuré, CPU modélisé), règle H, analyses.

## 2. Pourquoi (raison scientifique)
En T10 l'AP50 de la source avec YOLOv8n COCO a une médiane de 0,158 ; 7 séquences sur 10 sont sous 0,20. Un rapport de précision (AP50 compressé / AP50 source) calculé sur une base si faible est bruité. Sans encodage, sur les 10 mêmes séquences, les 6 détecteurs testés (notebooks test1 à test5) ont tous dépassé COCO sur 10 séquences sur 10.

## 3. Règle de choix du détecteur (écrite maintenant, appliquée aux 10 séquences déjà vues : POST HOC)
Critère retenu par la doctrinante : le détecteur qui a les meilleures valeurs dans la plupart des critères. Critères et résultats mesurés (AP50 source, 6 étiquettes, 10 séquences) :
- médiane : n1280 0,511 ; ENOT928 0,488 ; x1280 0,476 ; x640 0,466
- moyenne : x1280 0,503 ; x640 0,500 ; ENOT 0,483 ; n1280 0,476
- minimum : x1280 0,312 ; x640 0,278 ; n1280 0,195 ; ENOT 0,171
- rang moyen par séquence : meilleur pour x1280 (2,5)
YOLOv8x 1280 est le meilleur sur 3 critères sur 4 ; YOLOv8n 1280 reste meilleur sur la médiane. Ce choix a été fait en regardant les résultats sans encodage de ces 10 séquences : il n'est donc pas indépendant des données (à dire dans l'article). Un changement d'une ligne (DETECTOR_NAME) permet de relancer avec yolov8n_dronefreak ou yolov8s_enot.

## 4. Règle de calibration (identique à T10, appliquée avec le nouveau détecteur)
Sur 2 séquences de DÉVELOPPEMENT (uav0000273_00001_v, uav0000352_05980_v ; hors des 10 d'analyse), pour chaque codec on prend la valeur dont la rétention médiane d'AP50 est la plus proche de 95 %, 90 %, 80 %, 50 % (fonction `grid_from_dev_table`). Aucune séquence d'analyse n'est lue. VCM-RS : qualités 25, 30, 35, 40 fixées a priori (non calibrées) ; le choix de décaler vers la haute qualité vient du test H.264 (la rétention baisse plus vite à forte compression avec le nouveau détecteur). La qualité 25 de la chaîne combinée n'a pas été vérifiée.

## 5. Limites à écrire dans l'article (non vérifiées)
- Les poids sont entraînés sur VisDrone-DET : un recouvrement avec des scènes de VisDrone-VID n'est pas vérifié.
- Licences des poids (dronefreak : AGPL possible) non relues ; ENOT : Apache-2.0 vérifié.
- imgsz 1280 sur des images 640×360 agrandit les images : pas d'information nouvelle, coût de calcul plus élevé.
- Rétention avec le nouveau détecteur mesurée seulement pour H.264 (YOLOv8n et ENOT), pas pour YOLOv8x ni pour VCM-RS.
- Une seule plateforme (Colab T4) ; énergie CPU modélisée, non mesurée.
- Le banc de test rapide n'est pas le pipeline de l'article (pas d'étape yuv, écart ≈ 0,01).
- Le chiffrage de coût sous-estime la détection (constantes de YOLOv8n 640).
