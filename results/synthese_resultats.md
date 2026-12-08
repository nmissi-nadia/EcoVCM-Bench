# Synthèse automatique — profil B_recommended — empreinte protocole aac2a7de

Tout nombre ci-dessous est lu dans le fichier indiqué. Statuts : MESURÉ / MODÉLISÉ / ESTIMÉ comme dans la pré-inscription.

## Contrôle B1 (puissance GPU nette des encodeurs CPU)
_source : `results/b1_check.csv`_

| codec   |   median_w |   p90_w |   n |   share_below_thr |   thr_w | verdict                  |
|:--------|-----------:|--------:|----:|------------------:|--------:|:-------------------------|
| AV1_SVT |          0 |  0.0431 | 120 |                 1 |       2 | B1 CORRIGÉ (net < seuil) |
| H264    |          0 |  0.0736 | 120 |                 1 |       2 | B1 CORRIGÉ (net < seuil) |
| HEVC    |          0 |  0.0561 | 120 |                 1 |       2 | B1 CORRIGÉ (net < seuil) |

## Qualité des fenêtres de mesure
_source : `results/window_quality.csv`_

| codec          |   mean |   count | stage   |
|:---------------|-------:|--------:|:--------|
| AV1_SVT        |  1     |     120 | enc     |
| H264           |  1     |     120 | enc     |
| HEVC           |  1     |     120 | enc     |
| VCMRS-VTM      |  1     |      40 | enc     |
| VCMRS-combined |  0.975 |      40 | enc     |
| AV1_SVT        |  1     |     120 | dec     |
| H264           |  1     |     120 | dec     |
| HEVC           |  1     |     120 | dec     |
| VCMRS-VTM      |  0     |      40 | dec     |
| VCMRS-combined |  0.7   |      40 | dec     |

## Déterminisme des flux
_source : `results/determinism.csv`_

| codec   |   share_identical_bitstream |   count |
|:--------|----------------------------:|--------:|
| AV1_SVT |                           1 |      80 |
| H264    |                           1 |      80 |
| HEVC    |                           1 |      80 |

## Différences appariées (iso-débit, bootstrap sur séquences)
_source : `results/pairwise_summary.csv`_

| a         | b              | metric              |   mean_diff_b_minus_a |      ci_lo |      ci_hi |   n_sequences |   wilcoxon_p |   p_min_possible |
|:----------|:---------------|:--------------------|----------------------:|-----------:|-----------:|--------------:|-------------:|-----------------:|
| AV1_SVT   | H264           | d_ap50_gt           |               -0.042  |    -0.0785 |    -0.0082 |            10 |       0.1309 |           0.002  |
| AV1_SVT   | H264           | d_time_total_ms_img |              -57.2999 |   -68.4028 |   -46.6293 |            10 |       0.002  |           0.002  |
| AV1_SVT   | H264           | d_time_codec_ms_img |              -57.7359 |   -69.0751 |   -46.9036 |            10 |       0.002  |           0.002  |
| AV1_SVT   | H264           | d_e_total_j_img     |               -0.7841 |    -0.9217 |    -0.6513 |            10 |       0.002  |           0.002  |
| AV1_SVT   | H264           | d_e_codec_j_img     |               -0.7618 |    -0.8978 |    -0.6312 |            10 |       0.002  |           0.002  |
| AV1_SVT   | HEVC           | d_ap50_gt           |               -0.0287 |    -0.0655 |     0.0041 |            10 |       0.2324 |           0.002  |
| AV1_SVT   | HEVC           | d_time_total_ms_img |              -36.2668 |   -44.3136 |   -28.0428 |            10 |       0.002  |           0.002  |
| AV1_SVT   | HEVC           | d_time_codec_ms_img |              -35.9126 |   -43.4273 |   -28.649  |            10 |       0.002  |           0.002  |
| AV1_SVT   | HEVC           | d_e_total_j_img     |               -0.5181 |    -0.5983 |    -0.4443 |            10 |       0.002  |           0.002  |
| AV1_SVT   | HEVC           | d_e_codec_j_img     |               -0.4796 |    -0.5708 |    -0.392  |            10 |       0.002  |           0.002  |
| AV1_SVT   | VCMRS-VTM      | d_ap50_gt           |                0.0305 |    -0.0084 |     0.0672 |            10 |       0.2324 |           0.002  |
| AV1_SVT   | VCMRS-VTM      | d_time_total_ms_img |            14317.2    | 11504.3    | 17448.6    |            10 |       0.002  |           0.002  |
| AV1_SVT   | VCMRS-VTM      | d_time_codec_ms_img |            14314.2    | 11502.9    | 17445.5    |            10 |       0.002  |           0.002  |
| AV1_SVT   | VCMRS-VTM      | d_e_total_j_img     |              109.415  |    88.0463 |   133.411  |            10 |       0.002  |           0.002  |
| AV1_SVT   | VCMRS-VTM      | d_e_codec_j_img     |              109.179  |    87.8171 |   133.201  |            10 |       0.002  |           0.002  |
| AV1_SVT   | VCMRS-combined | d_ap50_gt           |               -0.0032 |    -0.0637 |     0.0397 |             7 |       0.4688 |           0.0156 |
| AV1_SVT   | VCMRS-combined | d_time_total_ms_img |             6453.81   |  5400.8    |  7842.42   |             7 |       0.0156 |           0.0156 |
| AV1_SVT   | VCMRS-combined | d_time_codec_ms_img |             6450.7    |  5397.88   |  7841.16   |             7 |       0.0156 |           0.0156 |
| AV1_SVT   | VCMRS-combined | d_e_total_j_img     |              151.959  |   128.087  |   182.48   |             7 |       0.0156 |           0.0156 |
| AV1_SVT   | VCMRS-combined | d_e_codec_j_img     |              151.648  |   127.846  |   182.168  |             7 |       0.0156 |           0.0156 |
| H264      | HEVC           | d_ap50_gt           |                0.0109 |    -0.0182 |     0.0442 |            10 |       0.6953 |           0.002  |
| H264      | HEVC           | d_time_total_ms_img |               18.3233 |    16.2168 |    20.5418 |            10 |       0.002  |           0.002  |
| H264      | HEVC           | d_time_codec_ms_img |               19.0685 |    16.468  |    21.768  |            10 |       0.002  |           0.002  |
| H264      | HEVC           | d_e_total_j_img     |                0.2306 |     0.1621 |     0.2909 |            10 |       0.002  |           0.002  |
| H264      | HEVC           | d_e_codec_j_img     |                0.2578 |     0.2257 |     0.2897 |            10 |       0.002  |           0.002  |
| H264      | VCMRS-VTM      | d_ap50_gt           |                0.075  |     0.0407 |     0.1103 |            10 |       0.0059 |           0.002  |
| H264      | VCMRS-VTM      | d_time_total_ms_img |            17544.4    | 13584.9    | 21556.4    |            10 |       0.002  |           0.002  |
| H264      | VCMRS-VTM      | d_time_codec_ms_img |            17541.6    | 13582.3    | 21553.4    |            10 |       0.002  |           0.002  |
| H264      | VCMRS-VTM      | d_e_total_j_img     |              134.37   |   104.166  |   164.851  |            10 |       0.002  |           0.002  |
| H264      | VCMRS-VTM      | d_e_codec_j_img     |              134.122  |   103.885  |   164.584  |            10 |       0.002  |           0.002  |
| HEVC      | VCMRS-VTM      | d_ap50_gt           |                0.0673 |     0.0295 |     0.1024 |            10 |       0.0137 |           0.002  |
| HEVC      | VCMRS-VTM      | d_time_total_ms_img |            14776.2    | 11519.3    | 18646      |            10 |       0.002  |           0.002  |
| HEVC      | VCMRS-VTM      | d_time_codec_ms_img |            14772.7    | 11516.8    | 18641.3    |            10 |       0.002  |           0.002  |
| HEVC      | VCMRS-VTM      | d_e_total_j_img     |              113.125  |    88.3178 |   142.526  |            10 |       0.002  |           0.002  |
| HEVC      | VCMRS-VTM      | d_e_codec_j_img     |              112.86   |    87.9939 |   142.265  |            10 |       0.002  |           0.002  |
| HEVC      | VCMRS-combined | d_ap50_gt           |               -0.0093 |    -0.0767 |     0.0651 |             4 |     nan      |         nan      |
| HEVC      | VCMRS-combined | d_time_total_ms_img |             7496.55   |  5875.71   |  9404.66   |             4 |     nan      |         nan      |
| HEVC      | VCMRS-combined | d_time_codec_ms_img |             7492.14   |  5871.42   |  9400.69   |             4 |     nan      |         nan      |
| HEVC      | VCMRS-combined | d_e_total_j_img     |              176.534  |   146.363  |   219.37   |             4 |     nan      |         nan      |
| HEVC      | VCMRS-combined | d_e_codec_j_img     |              176.248  |   146.18   |   219.131  |             4 |     nan      |         nan      |
| VCMRS-VTM | VCMRS-combined | d_ap50_gt           |               -0.0102 |    -0.0767 |     0.0587 |            10 |       0.5566 |           0.002  |
| VCMRS-VTM | VCMRS-combined | d_time_total_ms_img |              189.932  | -1034.78   |  2060.86   |            10 |       0.1602 |           0.002  |
| VCMRS-VTM | VCMRS-combined | d_time_codec_ms_img |              189.641  | -1035.44   |  2060.86   |            10 |       0.1602 |           0.002  |
| VCMRS-VTM | VCMRS-combined | d_e_total_j_img     |               95.1223 |    72.4949 |   122.197  |            10 |       0.002  |           0.002  |
| VCMRS-VTM | VCMRS-combined | d_e_codec_j_img     |               95.1076 |    72.4765 |   122.195  |            10 |       0.002  |           0.002  |

## Iso-précision : statuts
_source : `results/iso_precision_status.csv`_

| codec          |   cible | statut        |   n |
|:---------------|--------:|:--------------|----:|
| AV1_SVT        |    0.8  | inatteignable |   1 |
| AV1_SVT        |    0.8  | ok            |   9 |
| AV1_SVT        |    0.9  | inatteignable |   4 |
| AV1_SVT        |    0.9  | ok            |   6 |
| AV1_SVT        |    0.95 | inatteignable |   6 |
| AV1_SVT        |    0.95 | ok            |   4 |
| H264           |    0.8  | inatteignable |   1 |
| H264           |    0.8  | ok            |   9 |
| H264           |    0.9  | inatteignable |   3 |
| H264           |    0.9  | ok            |   7 |
| H264           |    0.95 | inatteignable |   6 |
| H264           |    0.95 | ok            |   4 |
| HEVC           |    0.8  | inatteignable |   1 |
| HEVC           |    0.8  | ok            |   9 |
| HEVC           |    0.9  | inatteignable |   5 |
| HEVC           |    0.9  | ok            |   5 |
| HEVC           |    0.95 | inatteignable |   5 |
| HEVC           |    0.95 | ok            |   5 |
| VCMRS-VTM      |    0.8  | inatteignable |   1 |
| VCMRS-VTM      |    0.8  | ok            |   7 |
| VCMRS-VTM      |    0.8  | sous_plage    |   2 |
| VCMRS-VTM      |    0.9  | inatteignable |   4 |
| VCMRS-VTM      |    0.9  | ok            |   6 |
| VCMRS-VTM      |    0.95 | inatteignable |   6 |
| VCMRS-VTM      |    0.95 | ok            |   4 |
| VCMRS-combined |    0.8  | inatteignable |   8 |
| VCMRS-combined |    0.8  | ok            |   2 |
| VCMRS-combined |    0.9  | inatteignable |   8 |
| VCMRS-combined |    0.9  | ok            |   2 |
| VCMRS-combined |    0.95 | inatteignable |   9 |
| VCMRS-combined |    0.95 | ok            |   1 |

## BD-rate (valides et non valides)
_source : `results/bd_rate.csv`_

| sequence           | ref   | codec          |   bd_rate_pct | statut                              |
|:-------------------|:------|:---------------|--------------:|:------------------------------------|
| uav0000013_01073_v | H264  | AV1_SVT        |      -14.2383 | ok (plage d'AP 0.276–0.578)         |
| uav0000013_01073_v | H264  | HEVC           |        2.6129 | ok (plage d'AP 0.276–0.581)         |
| uav0000013_01073_v | H264  | VCMRS-VTM      |      -42.9732 | ok (plage d'AP 0.276–0.581)         |
| uav0000013_01073_v | H264  | VCMRS-combined |      nan      | plages d'AP disjointes              |
| uav0000126_00001_v | H264  | AV1_SVT        |      nan      | ref: AP non monotone avec le débit  |
| uav0000126_00001_v | H264  | HEVC           |      nan      | ref: AP non monotone avec le débit  |
| uav0000126_00001_v | H264  | VCMRS-VTM      |      nan      | ref: AP non monotone avec le débit  |
| uav0000126_00001_v | H264  | VCMRS-combined |      nan      | ref: AP non monotone avec le débit  |
| uav0000143_02250_v | H264  | AV1_SVT        |       14.8462 | ok (plage d'AP 0.145–0.263)         |
| uav0000143_02250_v | H264  | HEVC           |       16.5848 | ok (plage d'AP 0.145–0.262)         |
| uav0000143_02250_v | H264  | VCMRS-VTM      |      -39.2886 | ok (plage d'AP 0.163–0.294)         |
| uav0000143_02250_v | H264  | VCMRS-combined |      nan      | plages d'AP disjointes              |
| uav0000145_00000_v | H264  | AV1_SVT        |      nan      | ref: AP non monotone avec le débit  |
| uav0000145_00000_v | H264  | HEVC           |      nan      | ref: AP non monotone avec le débit  |
| uav0000145_00000_v | H264  | VCMRS-VTM      |      nan      | ref: AP non monotone avec le débit  |
| uav0000145_00000_v | H264  | VCMRS-combined |      nan      | ref: AP non monotone avec le débit  |
| uav0000150_02310_v | H264  | AV1_SVT        |       14.74   | ok (plage d'AP 0.362–0.555)         |
| uav0000150_02310_v | H264  | HEVC           |       19.0493 | ok (plage d'AP 0.362–0.567)         |
| uav0000150_02310_v | H264  | VCMRS-VTM      |      -33.9315 | ok (plage d'AP 0.386–0.547)         |
| uav0000150_02310_v | H264  | VCMRS-combined |      nan      | plages d'AP disjointes              |
| uav0000239_12336_v | H264  | AV1_SVT        |      nan      | ref: AP non monotone avec le débit  |
| uav0000239_12336_v | H264  | HEVC           |      nan      | ref: AP non monotone avec le débit  |
| uav0000239_12336_v | H264  | VCMRS-VTM      |      nan      | ref: AP non monotone avec le débit  |
| uav0000239_12336_v | H264  | VCMRS-combined |      nan      | ref: AP non monotone avec le débit  |
| uav0000248_00001_v | H264  | AV1_SVT        |      nan      | test: AP non monotone avec le débit |
| uav0000248_00001_v | H264  | HEVC           |      -60.0834 | ok (plage d'AP 0.177–0.430)         |
| uav0000248_00001_v | H264  | VCMRS-VTM      |      -77.5891 | ok (plage d'AP 0.177–0.413)         |
| uav0000248_00001_v | H264  | VCMRS-combined |      nan      | test: AP non monotone avec le débit |
| uav0000289_06922_v | H264  | AV1_SVT        |      nan      | ref: AP non monotone avec le débit  |
| uav0000289_06922_v | H264  | HEVC           |      nan      | ref: AP non monotone avec le débit  |
| uav0000289_06922_v | H264  | VCMRS-VTM      |      nan      | ref: AP non monotone avec le débit  |
| uav0000289_06922_v | H264  | VCMRS-combined |      nan      | ref: AP non monotone avec le débit  |
| uav0000316_01288_v | H264  | AV1_SVT        |      -22.4575 | ok (plage d'AP 0.236–0.413)         |
| uav0000316_01288_v | H264  | HEVC           |       -4.0597 | ok (plage d'AP 0.162–0.400)         |
| uav0000316_01288_v | H264  | VCMRS-VTM      |      -58.2881 | ok (plage d'AP 0.267–0.413)         |
| uav0000316_01288_v | H264  | VCMRS-combined |      -58.511  | ok (plage d'AP 0.162–0.292)         |
| uav0000366_00001_v | H264  | AV1_SVT        |      -21.7346 | ok (plage d'AP 0.516–0.630)         |
| uav0000366_00001_v | H264  | HEVC           |      nan      | test: AP non monotone avec le débit |
| uav0000366_00001_v | H264  | VCMRS-VTM      |      nan      | test: AP non monotone avec le débit |
| uav0000366_00001_v | H264  | VCMRS-combined |      -67.8261 | ok (plage d'AP 0.477–0.591)         |

## Inversions de gagnant
_source : `results/winner_flips_summary.csv`_

| definition    | cost              |   flip_share |   ci_lo |   ci_hi |   n_cells |   n_sequences |
|:--------------|:------------------|-------------:|--------:|--------:|----------:|--------------:|
| iso-precision | time_total_ms_img |       0.9524 |  0.8889 |       1 |        21 |             9 |
| iso-precision | time_codec_ms_img |       0.9524 |  0.8889 |       1 |        21 |             9 |
| iso-precision | e_total_j_img     |       0.9524 |  0.8889 |       1 |        21 |             9 |
| iso-precision | e_codec_j_img     |       0.9524 |  0.8889 |       1 |        21 |             9 |
| iso-precision | e_total_j_img_lo  |       0.9048 |  0.8148 |       1 |        21 |             9 |
| iso-precision | e_total_j_img_hi  |       0.9524 |  0.8889 |       1 |        21 |             9 |
| iso-precision | e_codec_j_img_lo  |       0.9524 |  0.8889 |       1 |        21 |             9 |
| iso-precision | e_codec_j_img_hi  |       0.9524 |  0.8889 |       1 |        21 |             9 |

## Décision sur H (règle écrite avant calcul)
_source : `results/decision_H.json`_

- **iso-precision** : soutenue (séquences : 9, cellules : 21)

> La règle est appliquée telle qu'écrite ; elle ne dit pas POURQUOI il y a inversion (un encodeur plus lent mais plus économe en débit en produit presque toujours). À interpréter avec cette limite.

## Pareto (fréquence de non-dominance)
_source : `results/pareto_ap_rate_energy.csv`_

| codec          | param   |   value |   freq_non_dominance |   n_non_domine |   n_sequences |
|:---------------|:--------|--------:|---------------------:|---------------:|--------------:|
| AV1_SVT        | crf     |      36 |                  0.5 |              5 |            10 |
| AV1_SVT        | crf     |      42 |                  0.5 |              5 |            10 |
| AV1_SVT        | crf     |      54 |                  0.7 |              7 |            10 |
| AV1_SVT        | crf     |      63 |                  0.9 |              9 |            10 |
| H264           | crf     |      20 |                  0.7 |              7 |            10 |
| H264           | crf     |      24 |                  0.9 |              9 |            10 |
| H264           | crf     |      28 |                  1   |             10 |            10 |
| H264           | crf     |      36 |                  1   |             10 |            10 |
| HEVC           | crf     |      24 |                  0.5 |              5 |            10 |
| HEVC           | crf     |      32 |                  0.8 |              8 |            10 |
| HEVC           | crf     |      36 |                  0.8 |              8 |            10 |
| HEVC           | crf     |      40 |                  1   |             10 |            10 |
| VCMRS-VTM      | quality |      25 |                  0.4 |              4 |            10 |
| VCMRS-VTM      | quality |      30 |                  0.5 |              5 |            10 |
| VCMRS-VTM      | quality |      35 |                  0.8 |              8 |            10 |
| VCMRS-VTM      | quality |      40 |                  1   |             10 |            10 |
| VCMRS-combined | quality |      25 |                  0.6 |              6 |            10 |
| VCMRS-combined | quality |      30 |                  1   |             10 |            10 |
| VCMRS-combined | quality |      35 |                  0.9 |              9 |            10 |
| VCMRS-combined | quality |      40 |                  1   |              9 |             9 |

## Médianes par encodeur (descriptif : grilles différentes, PAS une comparaison à débit égal)
_source : `results/benchmark_v8.csv`_

| codec          |   n |   debit_median_kbps |   ap50_median |   retention_mediane |   temps_codec_ms_img |   e_codec_j_img |
|:---------------|----:|--------------------:|--------------:|--------------------:|---------------------:|----------------:|
| AV1_SVT        |  40 |             477.79  |        0.3602 |              0.804  |              79.7403 |          1.02   |
| H264           |  40 |             804.16  |        0.3646 |              0.8507 |              31.9664 |          0.3507 |
| HEVC           |  40 |             296.515 |        0.3091 |              0.6646 |              40.7395 |          0.4826 |
| VCMRS-VTM      |  40 |             278.955 |        0.372  |              0.7919 |           10153.2    |         77.63   |
| VCMRS-combined |  40 |              48.635 |        0.0953 |              0.2219 |            3785.18   |         80.9648 |
