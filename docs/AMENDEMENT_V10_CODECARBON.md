# Amendement V10 — contrôle croisé « CodeCarbon corrigé » (daté du 5 décembre 2026, écrit AVANT tout calcul)

**Statut : proposé, à valider par le groupe et l'encadrant avant exécution (AUTH["codecarbon_check"]).**
Ne modifie ni `PREREGISTRATION_V8.md`, ni les configurations, ni aucun résultat du run principal (V9, RUN_TAG « A »).

## Pourquoi
En V7, CodeCarbon (mode `cpu_load`) donnait une énergie CPU nulle pour beaucoup d'exécutions et un GPU « net » trompeur (repos mesuré à P8 = 9,57 W contre 26,96 W à P0 avec contexte CUDA). Le run principal n'utilise donc pas CodeCarbon (`use_codecarbon: False`). Le groupe veut savoir ce que donne CodeCarbon **bien configuré**, comme contrôle secondaire.

## Ce qui est corrigé
1. **Repos par état** : le GPU au repos est mesuré dans le même état (« nocuda ») que pendant l'encodage CPU ; GPU net = brut − repos de l'état.
2. **Fenêtres longues** : chaque mesure dure ≥ 20 s (relecture des commandes, comme dans le protocole principal).
3. **Puissance CPU imposée** : `force_cpu_power = cpu_w_per_core × THREADS` (8 W × 2 = 16 W), `tracking_mode="machine"`, `measure_power_secs=1`. Comme le repos CPU mesuré dans le même régime vaudrait aussi 16 W, « brut − repos » serait nul par construction : en mode imposé, CPU et RAM de CodeCarbon sont donc gardés **bruts** (puissance imposée × durée), seul le GPU est net.

## Plan de mesure
H.264, HEVC, AV1 (SVT-AV1) ; 1re séquence sélectionnée ; valeur médiane de la grille ; 3 répétitions ; 9 fenêtres au total. Chiffrage : `python ecovcm8_cli.py ccheck-cost` (≈ 4 min de calcul, ≈ 9 min de session, SUPPOSÉ).

## Critères (écrits avant calcul, évalués mécaniquement)
- **C1** |P_GPU_net(CodeCarbon) − P_GPU_net(nous)| ≤ 1,0 W dans toutes les fenêtres (les deux lisent le compteur NVML : contrôle d'implémentation, pas une validation indépendante).
- **C2** 100 % des fenêtres ≥ 0,9 × 20 s.
- **C3** énergie CPU CodeCarbon > 0 dans 100 % des fenêtres.
- **C4** (information seulement, sans seuil) rapport énergie CPU CodeCarbon / énergie CPU modélisée, par codec.

## Limites déclarées (à reprendre dans le supplément si le contrôle est exécuté)
- Le CPU reste **ESTIMÉ** dans les deux cas. Avec une puissance imposée, C4 reflète surtout le taux d'occupation des cœurs (secondes-CPU / (durée × threads)) ; ce n'est pas une mesure.
- Pas de validation par un wattmètre externe ; RAPL illisible sous Colab ; la RAM est exclue du total principal.
- 1 séquence, 3 encodeurs, 3 répétitions : contrôle d'implémentation, pas une étude statistique.
- Résultat négatif (C1, C2 ou C3 faux) conservé et rapporté tel quel.

## Ce que ce contrôle ne change pas
Les conclusions de l'article reposent sur : GPU MESURÉ (NVML net), CPU MODÉLISÉ, total ESTIMÉ, avec sensibilité CPU ×0,5 / ×1,5. Rien n'est choisi sur ce contrôle.
