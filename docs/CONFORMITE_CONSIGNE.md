# Conformité à la consigne (mission V8 + brief S6) — vérification honnête

Légende : OK (vérifié en local) · PARTIEL · À FAIRE · NON VÉRIFIÉ (dépend de Colab ou du groupe). « Tous les tests passent » n'est jamais présenté comme « 100 % ».

| Exigence | Où / comment | État |
|---|---|---|
| Même détecteur, mêmes prétraitements pour tous | un seul bloc DETECTOR ; contrôle `validation_protocol.csv` (1 signature) | OK (test) |
| Aucune équivalence CRF/QP/preset supposée | grille par encodeur, paramètre natif, `check_config` | OK |
| Interpolation dans la plage commune seulement, pas d'extrapolation | `interp_log` NaN hors plage ; `common_budgets` | OK (test, recalcul V7) |
| Tous les bits de reconstruction comptés | VCM-RS : somme de tous les fichiers du flux ; baselines : flux élémentaire ; AV1 : charge utile (conteneur à côté) | OK (local) ; VCM-RS réel NON VÉRIFIÉ |
| Encodeur / pipeline VCM / implémentation distinguée | noms `VCMRS-*`, texte « logiciel de référence » dans la pré-inscription | OK (texte) |
| Temps et énergie par étape sans double compte | fenêtres séparées enc / dec / inf ; composants VCM-RS dans leur propre journal (ne s'ajoutent pas au total d'étape) | OK (conception) ; composants : NON VÉRIFIÉ sur VCM-RS réel |
| Répétitions traçables | clé `run_id|repK`, ordre aléatoire à graine fixe, `runs_by_rep.csv` conservé | OK (test) |
| Données brutes jamais remplacées par des agrégats | JSONL append-only ; agrégats en plus ; empreintes SHA-256 | OK |
| Périmètre de débit défini par pipeline | pré-inscription §4 | OK |
| Unité statistique = séquence | bootstrap sur séquences ; Wilcoxon par séquence ; pas de test si n<5 | OK (test) |
| MESURÉ / ESTIMÉ / SUPPOSÉ distingués | `m_status`, docstring énergie, pré-inscription §5, chiffrage | OK |
| Jamais inventer une référence | bibliographie : titres non retrouvés marqués NON RETROUVÉ | OK |
| Pas de « premier au monde », pas de promesse Q1 | pré-inscription §10 | OK |
| Rien lancé sans autorisation ; coût annoncé | drapeaux `AUTH`, `ecovcm8_cost.py`, refus testés | OK (test) |
| V7 intact | `legacy_v7/` + SHA256SUMS ; aucune écriture dans les résultats V7 | OK |
| Configurations gelées jamais écrasées | `init` refuse un contenu différent | OK (test) |
| VCM-RS modifié seulement avec sauvegarde | `.ecovcm.bak` / `.ecovcm_original` ; correctifs listés | OK (code V7 repris) ; NON VÉRIFIÉ sur Colab |
| Pas de mot de passe / jeton / clé dans le code | aucun ; notebook le rappelle | OK |
| Rien de lourd dans Git ; pas de `git push` | le paquet n'a ni images ni flux ; aucun push effectué | OK |
| Reprise automatique après coupure Colab | tâches idempotentes + checkpoint Drive | OK (local) ; coupure réelle NON VÉRIFIÉ |
| Rien choisi sur le test final | calibration sur séquences de développement ; décision écrite et validée | PARTIEL : séquences de développement NON VÉRIFIÉES ; les 7 séquences ont déjà été vues en V7 (limite déclarée) |
| Cause de B1 | D2 prévu | NON VÉRIFIÉ |
| Validité AP50 | validation pycocotools prévue | NON VÉRIFIÉ |
| Validation scientifique des résultats | après exécution + relecture du groupe | À FAIRE (jamais « VALIDÉ » avant) |

---

# Audit contre le texte ORIGINAL du brief S6 (5 décembre 2026, 22 h) — écrit avant l'exécution du run T10

| Exigence du brief | Ce que fait le projet | État |
|---|---|---|
| Question : meilleur compromis précision / débit / énergie, et dépendance au **contenu, point de fonctionnement et plateforme** | contenu : descripteurs + tableau de préférence ; point de fonctionnement : niveaux de compression et cibles de rétention ; **plateforme : UNE seule (Colab T4)** | PARTIEL — la dépendance à la plateforme n'est PAS testée : à écrire comme limite, et à ne pas affirmer |
| Facteurs : encodeur, **preset**, niveau, contenu, **résolution**, taille/densité des objets, mouvement, plateforme | encodeur ✔ ; niveau ✔ ; contenu, taille, densité, mouvement ✔ (descripteurs, descriptif) ; **preset : un seul par encodeur** (H.264/HEVC « medium », SVT-AV1 « 8 ») ; **résolution : une seule de travail (≤ 640 px)** | PARTIEL — preset et résolution NON variés : limites déclarées |
| Baselines : inférence sur les sources ; encodeur fixe de référence ; meilleur débit–précision ; meilleur énergie–précision ; solutions non dominées précision–débit–temps–énergie | `stage_reference` (sources) ; REFERENCE_CODEC = H264 ; iso-précision / iso-débit ; inversions avec coûts d'énergie ; Pareto précision–débit–temps–énergie **ajouté en V10** (`pareto_ap_rate_time_energy.csv`) | OK (local) ; Pareto 4D : AJOUTÉ, testé sur données V9 et synthétiques |
| Plan 1–7 (≥ 4 séquences, plusieurs points, qualité visuelle complémentaire, temps et énergie séparés par étape, comparaison à précision et débit comparables avec répétitions, Pareto + préférences par contenu) | 10 séquences prévues (T10), PSNR-Y/SSIM-Y, fenêtres séparées enc/dec/inf, 4 valeurs par codec, 3 répétitions sur les 10 séquences, iso-précision/iso-débit, tableau de préférence | OK (conception) ; exécution Colab T4 NON VÉRIFIÉE |
| Critère de réussite : dire quantitativement si l'énergie modifie le choix débit–précision ; plages communes et configurations exactes | `decision_H.json` (règle écrite avant calcul), `iso_precision_status.csv`, configuration gelée + CSV | OK (conception) ; limite : la règle ne dit pas POURQUOI il y a inversion |
| Livrables : scripts communs, **versions, licences** et configurations exactes, logs bruts + tableau consolidé, scripts d'interpolation/figures, README | scripts ✔ ; versions ✔ (`provenance`) ; **licences : NON LUES** (le projet liste seulement les fichiers LICENSE) ; logs bruts ✔ ; README ✔ | PARTIEL — **licences et conditions d'utilisation de VCM-RS NON VÉRIFIÉES** : le brief demande un accès et des conditions vérifiés ; à faire par une personne du groupe |
| Figures : précision vs débit ; **qualité visuelle vs débit** ; **précision vs énergie d'encodage** et totale ; précision vs temps ; **frontières de Pareto** ; **tableau des conditions de préférence** | F1 ✔ ; F6 (qualité, **ajoutée**) ; F7 (énergie d'encodage, **ajoutée**) et F2 (totale) ; F3 ✔ ; F8 (Pareto, **ajoutée**) ; `preference_conditions.csv` (**ajouté**) | AJOUTÉ en V10 (V9 n'avait que F1–F5) ; testé sur données V9 ; Colab NON VÉRIFIÉ |
| Structure du papier incl. « dépendance au contenu **et au matériel** » | contenu ✔ ; matériel : une seule plateforme | PARTIEL — la section « matériel » ne peut être qu'une limite |
| Checklist : distinguer encodeur / pipeline VCM / implémentation MPEG VCM ; pas de QP ou presets supposés équivalents ; même modèle et prétraitements ; précision machine = critère principal ; tous les bits ; coûts par composant et global ; pas de « meilleur encodeur » sans conditions | noms `VCMRS-*` ; grille par encodeur ; un seul bloc DETECTOR ; AP50 principal ; bits comptés ; temps par étape (F5), composants VCM-RS à part ; conditions toujours précisées | OK (conception) ; coûts d'énergie **par étape** : tableau à vérifier dans les résultats T10 |
| Repli : si plusieurs implémentations MPEG VCM ne sont pas accessibles, adapter explicitement le titre | une seule implémentation MPEG VCM (VCM-RS) | À FAIRE dans le papier : titre du type « comparaison d'encodeurs ouverts pour chaînes VCM », sans prétendre comparer plusieurs implémentations MPEG VCM |
