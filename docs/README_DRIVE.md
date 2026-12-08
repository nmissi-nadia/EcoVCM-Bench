# Dossier ecovcm_v12 à poser sur Google Drive

Posez ce dossier entier (src, configs, docs) ici : `MyDrive/EcoVCM_Colab/ecovcm_v12/`
à côté de `VisDrone/` et de `VCM-RS-clean.tar.gz`. Le notebook `EcoVCM_Bench_v12.ipynb` copie `ecovcm_v12/` dans la session (rien n'est embarqué dans le notebook).
Ordre : cellule 3 avec `GO = False` (télécharge les poids, affiche un chiffrage provisoire) → lire → `GO = True` → relancer la cellule 3 (calibration ≈ 15 à 25 min) → Exécuter tout.
Fichier de sélection T10 (`selection_sequences_T10.json`) : dans `MyDrive/EcoVCM_V8_Results/` (créé par T10) ; sinon la règle fixe le recalcule. Les poids du détecteur sont mis en cache dans `EcoVCM_V8_Results/models/`.
