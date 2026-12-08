"""Génère les deux figures du README à partir des résultats du run T12.
Usage (depuis la racine du dépôt) : python scripts/make_readme_figures.py
Entrée : results/benchmark_v8.csv
Sorties : docs/img/retention_vs_debit.png, docs/img/energie_par_etape.png"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"H264": "H.264 (x264)", "HEVC": "HEVC (x265)", "AV1_SVT": "AV1 (SVT-AV1)",
         "VCMRS-VTM": "VCM-RS, VTM seul", "VCMRS-combined": "VCM-RS, outils combinés (partiel)"}
COL = {"H264": "#16365c", "HEVC": "#2ca58d", "AV1_SVT": "#e8702a", "VCMRS-VTM": "#1f77b4", "VCMRS-combined": "#d0457f"}

def style(ax):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(axis="y", lw=0.4, alpha=0.6)

# Figure 1 : rétention médiane en fonction du débit médian
b = pd.read_csv("results/benchmark_v8.csv")
m = (b.groupby(["codec", "value"]).agg(kbps=("bitrate_kbps", "median"), ret=("ap_retention", "median")).reset_index())
fig, ax = plt.subplots(figsize=(7.2, 4.2))
for c in NAMES:
    s = m[m.codec == c].sort_values("kbps")
    ax.plot(s.kbps, s.ret * 100, marker="o", ms=4.5, lw=1.8, color=COL[c], ls="--" if c == "VCMRS-combined" else "-", label=NAMES[c])
ax.axhline(80, color="grey", ls=(0, (5, 4)), lw=0.9)
ax.text(21, 81.5, "80 % de l'AP50 de la source", fontsize=8, color="dimgray")
ax.set_xscale("log"); ax.set_xlim(20, 3000); ax.set_ylim(0, 100)
ax.set_xticks([25, 50, 100, 250, 500, 1000, 2500]); ax.set_xticklabels(["25", "50", "100", "250", "500", "1000", "2500"])
ax.set_xlabel("Débit médian (kb/s, échelle logarithmique)"); ax.set_ylabel("Rétention médiane de l'AP50 (%)")
style(ax); ax.legend(frameon=False, loc="lower right", fontsize=8)
ax.set_title("Précision conservée en fonction du débit (10 séquences, médiane)", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig("docs/img/retention_vs_debit.png", dpi=200); plt.close(fig)

# Figure 2 : énergie par image et par étape (médiane sur toutes les configurations de chaque codec)
e = b.assign(det_j_img=b.inf_m_total_j / b.n_frames)   # même définition que la figure F13 (src/ecovcm8_figures.py)
g = e.groupby("codec")[["enc_m_total_j_img", "dec_m_total_j_img", "det_j_img"]].median().reindex(list(NAMES))
fig, ax = plt.subplots(figsize=(7.2, 4.2))
w = 0.26
for i, (col, lab, colr) in enumerate([("enc_m_total_j_img", "encodage", "#1f77b4"), ("dec_m_total_j_img", "décodage", "#2ca58d"), ("det_j_img", "détection", "#e8702a")]):
    ax.bar([k + (i - 1) * w for k in range(len(g))], g[col], w, color=colr, label=lab)
ax.set_yscale("log"); ax.set_xticks(range(len(g))); ax.set_xticklabels(["H.264", "HEVC", "AV1", "VCM-RS\nVTM seul", "VCM-RS\ncombiné"], fontsize=8)
ax.set_ylabel("Énergie par image (J, échelle log), estimée"); style(ax); ax.legend(frameon=False, fontsize=8)
ax.set_title("Énergie par étape : GPU mesuré + CPU modélisé", fontsize=10, loc="left")
fig.tight_layout(); fig.savefig("docs/img/energie_par_etape.png", dpi=200); plt.close(fig)
print(m.round(4).to_string()); print(g.round(3).to_string())
