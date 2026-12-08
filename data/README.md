
# Données

Ce dossier ne contient **aucune donnée**. Le banc d'essai lit VisDrone-VID depuis Google Drive pendant l'exécution sur Colab ; rien n'est versionné ici, pour deux raisons : la taille des vidéos, et les conditions d'utilisation de VisDrone, que ce dépôt ne peut pas redistribuer.

## Jeu de données utilisé

| | |
|---|---|
| Jeu de données | VisDrone2019-VID, split `VisDrone2019-VID-train` |
| Nature | vidéos tournées par drone, fournies sous forme d'images JPEG numérotées, avec annotations de boîtes par objet |
| Référence | Zhu et al., « Detection and Tracking Meet Drones Challenge », IEEE TPAMI 44(11), 2022 (arXiv:2001.06303) |
| Source | page officielle du jeu de données VisDrone (équipe AISKYEYE) : le téléchargement et les conditions d'utilisation sont à lire là, pas ici |

Nous n'avons pas relu les conditions d'utilisation de VisDrone pour ce dépôt : à lire avant toute redistribution des images, des annotations ou des flux dérivés.

## Organisation attendue sur Google Drive

Le code (`find_visdrone_splits` et `list_sequences` dans `src/ecovcm8_lib.py`) cherche, sous `Mon Drive/EcoVCM_Colab/VisDrone/`, un dossier par split avec deux sous-dossiers :

```text
VisDrone/
└── VisDrone2019-VID-train/
    ├── sequences/
    │   └── uav0000013_01073_v/        # une séquence = un dossier d'images JPEG numérotées
    │       ├── 0000001.jpg
    │       └── ...
    └── annotations/
        └── uav0000013_01073_v.txt     # une annotation = un fichier texte par séquence
```

Le nom du fichier d'annotation doit être celui du dossier de la séquence, suivi de `.txt`. Une séquence sans annotation est écartée de la sélection.

## Séquences du run T12

| Rôle | Séquences |
|---|---|
| Analyse (10) | `uav0000013_01073_v`, `uav0000126_00001_v`, `uav0000143_02250_v`, `uav0000145_00000_v`, `uav0000150_02310_v`, `uav0000239_12336_v`, `uav0000248_00001_v`, `uav0000289_06922_v`, `uav0000316_01288_v`, `uav0000366_00001_v` |
| Développement (2) | `uav0000273_00001_v`, `uav0000352_05980_v` : servent seulement à calibrer la grille de réglages, jamais analysées |

Les 10 séquences d'analyse sont choisies par une règle fixe, écrite avant tout calcul : tri par nombre de boîtes valides par image, découpe en 10 groupes de tailles égales, élément médian de chaque groupe (`docs/AMENDEMENT_V10_TRAIN10.md`, fonction `select_density_bins`). La liste choisie est aussi dans `results/benchmark_v8.csv`.

## Format des annotations

Chaque ligne d'un fichier d'annotation décrit une boîte, avec dix colonnes séparées par des virgules : `frame`, `track_id`, `x`, `y`, `w`, `h`, `flag`, `category`, `truncation`, `occlusion`.

- `flag` vaut 1 pour une boîte valide ; seules les boîtes valides de catégorie 1 à 10 comptent comme vérité terrain.
- Les catégories VisDrone sont : 0 régions ignorées, 1 pedestrian, 2 people, 3 bicycle, 4 car, 5 van, 6 truck, 7 tricycle, 8 awning-tricycle, 9 bus, 10 motor, 11 others.
- Le banc d'essai évalue **6 étiquettes** : person (pedestrian et people réunis), bicycle, car, truck, bus, motorcycle. Les objets de catégorie van, tricycle et awning-tricycle ne sont pas évalués ; leur boîte devient une région ignorée (une détection qui la recouvre sur au moins 50 % de sa surface n'est pas pénalisée).

## Préparation des images

Pour chaque séquence d'analyse, le code (`ecovcm8_lib.py`) :

1. prend les 24 premières images (décalage 0, pas 1) ;
2. les redimensionne pour que le grand côté fasse 640 pixels (interpolation `INTER_AREA`), soit 640 × 360 ;
3. met les boîtes d'annotation à la même échelle ;
4. produit une source de référence unique, un fichier Y4M non compressé en `yuv420p` à 30 images par seconde, que tous les encodeurs reçoivent.

Ces fichiers (`source.y4m`, images de référence, flux compressés, images décodées, détections) sont créés dans le dossier de travail de Colab. Ils ne sont **pas** versionnés. Les détections du run T12 (150 Mo) ne sont pas dans le dépôt non plus ; leurs empreintes SHA-256 sont dans `results/provenance_checksums.json`.

## Retrouver les mêmes données

Il n'y a pas de script de téléchargement dans ce dépôt. Pour reproduire le run :

1. télécharger VisDrone2019-VID-train depuis la page officielle de VisDrone ;
2. le poser sur Drive selon l'organisation ci-dessus ;
3. lancer le notebook `notebook/EcoVCM_Bench_v12.ipynb` (voir le README à la racine) : il recalcule la sélection des 10 séquences avec la règle fixe.

Les résultats mesurés sur ces données sont dans `results/` (voir `results/README.md`).