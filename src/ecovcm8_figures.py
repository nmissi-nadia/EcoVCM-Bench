"""ecovcm8_figures.py — figures de l'article, produites UNIQUEMENT à partir des CSV de results/ (aucun chiffre en dur). Chaque figure écrit aussi le CSV tracé
(results/figures/<nom>.csv) pour qu'un relecteur puisse refaire le graphique. Palette sûre pour le daltonisme (Okabe-Ito), un marqueur par codec.

V10 : correction des défauts d'affichage constatés sur les figures V9 (aucune donnée ni statistique n'est modifiée) :
  F1  étiquette d'axe qui chevauchait le titre de la rangée du dessous, titres tronqués, légende posée sur les courbes, étiquettes d'axe y qui se touchent ;
  F2/F3 titre d'axe x coupé par le bord, légende sur les courbes ;
  F4  étiquettes tronquées (« iso-debit ( | … »), 16 lignes redondantes (variantes ×0,5 / ×1,5 mélangées aux lignes principales), titre d'axe coupé ;
  F5  titre d'axe y coupé, barres H.264 / HEVC / AV1 invisibles à côté de VCM-RS (échelle linéaire en empilement) → barres groupées, échelle log.
Les couleurs et marqueurs par codec sont inchangés (ordre alphabétique des codecs), pour que les figures V9 et V10 restent comparables."""
from __future__ import annotations
from pathlib import Path
import textwrap
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import ecovcm8_lib as L

PAL = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]
MRK = ["o", "s", "^", "D", "v", "P", "X", "*"]
DPI = 200

def _style(codecs):
    return {c: (PAL[i % len(PAL)], MRK[(i + i // len(PAL)) % len(MRK)]) for i, c in enumerate(sorted(codecs))}     # couleur+marqueur distincts même au-delà de 8 codecs

def _wrap(t, width):
    return "\n".join(textwrap.wrap(t, width))

def _save(fig, P, name, data=None):
    out = P.figures; out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=DPI, bbox_inches="tight", pad_inches=0.15); plt.close(fig)
    if data is not None:
        data.to_csv(out / f"{name}.csv", index=False)

def _plain_x(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())

def _short_seq(s):
    s = str(s)
    return s[:-2] if s.endswith("_v") else s

def fig_ap_vs_rate(df, P):
    seqs = sorted(df.sequence.unique()); st = _style(df.codec.unique()); n = len(seqs); cols = min(4, n); rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.7 * cols, 3.0 * rows + 0.6), squeeze=False, sharex=True, constrained_layout=True)
    for ax, s in zip(axs.ravel(), seqs):
        g = df[df.sequence == s]
        for c, gg in g.groupby("codec"):
            gg = gg.sort_values("bitrate_kbps"); ax.plot(gg.bitrate_kbps, gg.ap50_gt, color=st[c][0], marker=st[c][1], ms=4, lw=1.2, label=c)
        ref = g.ap50_ref_source.iloc[0] if "ap50_ref_source" in g else None
        if ref is not None and np.isfinite(ref):
            ax.axhline(ref, color="grey", ls=":", lw=1)
            ax.set_ylim(-0.03 * ref, max(ref, g.ap50_gt.max()) * 1.08)
        ax.set_xscale("log"); _plain_x(ax)
        ax.set_title(f"{_short_seq(s)}" + (f"  (source : {ref:.3f})" if ref is not None and np.isfinite(ref) else ""), fontsize=9, loc="left")
        ax.tick_params(labelsize=8)
    for k, ax in enumerate(axs.ravel()):
        if k % cols == 0 and k < n:
            ax.set_ylabel("AP50", fontsize=9)
        if k >= n:
            continue
        if k >= n - cols:                                   # dernière rangée occupée : titre d'axe x
            ax.set_xlabel("débit (kb/s, échelle log)", fontsize=9)
    handles = [Line2D([0], [0], color=st[c][0], marker=st[c][1], ms=5, lw=1.2, label=c) for c in sorted(st)]
    if "ap50_ref_source" in df:
        handles.append(Line2D([0], [0], color="grey", ls=":", lw=1, label="AP50 de la source (non compressée)"))
    spare = [ax for k, ax in enumerate(axs.ravel()) if k >= n]
    if spare:                                               # légende dans une case vide : jamais sur les courbes
        spare[0].axis("off"); spare[0].legend(handles=handles, loc="center left", fontsize=8, frameon=False)
        for ax in spare[1:]:
            ax.axis("off")
    else:
        fig.legend(handles=handles, loc="outside lower center", ncol=min(len(handles), 3), fontsize=8, frameon=False)
    fig.suptitle("Précision (AP50) en fonction du débit, par séquence (l'échelle verticale diffère d'une séquence à l'autre)", fontsize=10)
    _save(fig, P, "F1_ap_vs_debit", df[["sequence", "codec", "value", "bitrate_kbps", "ap50_gt", "ap50_ref_source"]])

def fig_cost_vs_ap(df, P, cost, label, name):
    if cost not in df or df[cost].notna().sum() == 0:
        return
    st = _style(df.codec.unique()); fig, ax = plt.subplots(figsize=(6.2, 4.0), constrained_layout=True)
    for c, g in df.groupby("codec"):
        m = g.groupby("value").agg(x=(cost, "median"), y=("ap_retention", "median")).reset_index(); ax.plot(m.x, m.y, color=st[c][0], marker=st[c][1], ms=5, lw=1.2, label=c)
    ax.set_xscale("log"); _plain_x(ax)
    ax.set_xlabel(_wrap(label + " — médiane sur les séquences, échelle log", 60), fontsize=9); ax.set_ylabel("rétention d'AP50 (médiane)", fontsize=9)
    ax.set_ylim(-0.03, 1.05); ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), title="codec", title_fontsize=8)   # hors du graphique
    _save(fig, P, name, df[["sequence", "codec", "value", cost, "ap_retention"]])

_COST_LABEL = {"time_total_ms_img": "temps total", "time_codec_ms_img": "temps codec (encodage + décodage)",
               "e_total_j_img": "énergie totale (ESTIMÉE)", "e_codec_j_img": "énergie codec (ESTIMÉE)"}
_DEF_LABEL = {"iso-precisi": "À précision commune (iso-précision)", "iso-debit": "À débit commun (iso-débit)"}

def _cost_name(c):
    base, suf = c, ""
    for s_, t_ in (("_lo", "  [CPU × 0,5]"), ("_hi", "  [CPU × 1,5]")):
        if c.endswith(s_):
            base, suf = c[: -len(s_)], t_
    return _COST_LABEL.get(base, base) + suf

def fig_flips(path_csv, P):
    f = pd.read_csv(path_csv)
    if f.empty:
        return
    f = f.assign(def_key=f.definition.map(lambda d: "iso-debit" if str(d).startswith("iso-d") else "iso-precisi")); keys = [k for k in ("iso-precisi", "iso-debit") if (f.def_key == k).any()]
    order = ["time_total_ms_img", "time_codec_ms_img", "e_total_j_img", "e_codec_j_img"]
    def rank(c):
        base = c[:-3] if c.endswith(("_lo", "_hi")) else c
        return (order.index(base) if base in order else 99, {"": 0, "_lo": 1, "_hi": 2}[c[-3:] if c.endswith(("_lo", "_hi")) else ""])
    fig, axs = plt.subplots(len(keys), 1, figsize=(7.4, 0.33 * len(f) + 0.5 * len(keys) + 1.6), sharex=True, squeeze=False, constrained_layout=True,
                            gridspec_kw={"height_ratios": [max(1, (f.def_key == k).sum()) for k in keys]})
    for ax, k in zip(axs.ravel(), keys):
        g = f[f.def_key == k].assign(r=lambda d: d.cost.map(rank)).sort_values("r", ascending=False).reset_index(drop=True); y = np.arange(len(g))
        multi = g.n_sequences.iloc[0] >= 2
        for i, row in g.iterrows():
            main = not str(row.cost).endswith(("_lo", "_hi"))
            if multi:
                ax.errorbar(row.flip_share, i, xerr=[[row.flip_share - row.ci_lo], [row.ci_hi - row.flip_share]], fmt="o" if main else "s", color=PAL[0] if main else "#7a9fbf", ms=5, capsize=3, lw=1.2)
            else:
                ax.plot(row.flip_share, i, "o", mfc="white", mec=PAL[0], ms=6)                  # 1 séquence : pas d'intervalle, marqueur creux
        ax.axvline(0, color="grey", lw=0.8); ax.set_yticks(y); ax.set_yticklabels([_cost_name(c) for c in g.cost], fontsize=8); ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.7, len(g) - 0.3)
        ns, nc = int(g.n_sequences.iloc[0]), int(g.n_cells.iloc[0])
        ax.set_title(f"{_DEF_LABEL[k]} — {nc} cellules, {ns} séquence{'s' if ns > 1 else ''}" + ("" if multi else " : pas d'intervalle (marqueur creux)"), fontsize=9, loc="left")
        ax.tick_params(axis="x", labelsize=8)
    axs.ravel()[-1].set_xlabel(_wrap("part de cellules où le gagnant « débit / précision » diffère du gagnant « coût » (IC95 % par bootstrap sur les séquences)", 70), fontsize=9)
    _save(fig, P, "F4_inversions_de_gagnant", f.drop(columns=["def_key"]))

def fig_time_stack(df, P):
    need = ["enc_ms_img", "dec_ms_img", "inf_s", "n_frames"]
    if not all(c in df for c in need):
        return
    d = df.assign(det_ms_img=1000 * df.inf_s / df.n_frames).groupby("codec")[["enc_ms_img", "dec_ms_img", "det_ms_img"]].median()
    fig, ax = plt.subplots(figsize=(7.0, 4.0), constrained_layout=True); x = np.arange(len(d)); w = 0.26
    for j, (col, lab, colr) in enumerate((("enc_ms_img", "encodage", PAL[0]), ("dec_ms_img", "décodage", PAL[2]), ("det_ms_img", "détection", PAL[1]))):
        ax.bar(x + (j - 1) * w, d[col].clip(lower=1e-3), w, label=lab, color=colr)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(d.index, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("ms par image\n(médiane de toutes les configurations, échelle log)", fontsize=9); ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), title="étape", title_fontsize=8)
    _save(fig, P, "F5_temps_par_etape", d.reset_index())

def fig_quality_vs_rate(df, P):
    """Consigne S6 : qualité visuelle (complément) en fonction du débit. PSNR-Y et SSIM-Y de la reconstruction par rapport à la source ; médianes sur les séquences."""
    cols = [("psnr_y_db", "PSNR-Y (dB)"), ("ssim_y", "SSIM-Y")]
    cols = [c for c in cols if c[0] in df and df[c[0]].notna().any()]
    if not cols:
        return
    st = _style(df.codec.unique()); fig, axs = plt.subplots(1, len(cols), figsize=(4.4 * len(cols) + 1.4, 3.8), squeeze=False, constrained_layout=True)
    for ax, (col, lab) in zip(axs.ravel(), cols):
        for c, g in df.groupby("codec"):
            m = g.groupby("value").agg(x=("bitrate_kbps", "median"), y=(col, "median")).reset_index().sort_values("x"); ax.plot(m.x, m.y, color=st[c][0], marker=st[c][1], ms=5, lw=1.2, label=c)
        ax.set_xscale("log"); _plain_x(ax); ax.set_xlabel("débit (kb/s, médiane, échelle log)", fontsize=9); ax.set_ylabel(lab + " (médiane)", fontsize=9); ax.tick_params(labelsize=8)
    axs.ravel()[-1].legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), title="codec", title_fontsize=8)
    fig.suptitle("Qualité visuelle (complément) en fonction du débit : critère secondaire, la précision machine reste le critère principal", fontsize=9)
    _save(fig, P, "F6_qualite_vs_debit", df[["sequence", "codec", "value", "bitrate_kbps"] + [c for c, _ in cols]])

def fig_pareto(df, P):
    """Consigne S6 : frontières de Pareto. Part des séquences où chaque configuration est non dominée : (a) en précision–débit seulement (marqueur creux), (b) en précision–débit–temps–énergie
    (marqueur plein). Un écart entre les deux marqueurs = l'ajout du temps et de l'énergie modifie l'ensemble des choix non dominés. Énergie ESTIMÉE."""
    import ecovcm8_analysis as A
    o2, o4 = ["ap50_gt", "bitrate_kbps"], ["ap50_gt", "bitrate_kbps", "time_total_ms_img", "e_total_j_img"]
    if not all(o in df for o in o4):
        return
    p2 = A.pareto_per_sequence(df, o2).rename(columns={"freq_non_dominance": "ap_debit"}); p4 = A.pareto_per_sequence(df, o4).rename(columns={"freq_non_dominance": "ap_debit_temps_energie"})
    t = p2[["codec", "param", "value", "ap_debit", "n_sequences"]].merge(p4[["codec", "param", "value", "ap_debit_temps_energie"]], on=["codec", "param", "value"]).sort_values(["codec", "value"], ascending=[False, False]).reset_index(drop=True)
    st = _style(df.codec.unique()); fig, ax = plt.subplots(figsize=(7.0, 0.27 * len(t) + 1.8), constrained_layout=True); y = np.arange(len(t))
    for i, r in t.iterrows():
        ax.plot([r.ap_debit, r.ap_debit_temps_energie], [i, i], color="#bbbbbb", lw=1, zorder=1)
        ax.plot(r.ap_debit, i, "o", mfc="white", mec=st[r.codec][0], ms=6, zorder=2); ax.plot(r.ap_debit_temps_energie, i, "o", color=st[r.codec][0], ms=6, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels([f"{r.codec}  {r.param}={r.value}" for r in t.itertuples()], fontsize=7); ax.set_ylim(-0.7, len(t) - 0.3); ax.set_xlim(-0.04, 1.04)
    ax.set_xlabel(_wrap("part des séquences où la configuration est non dominée (par séquence)", 60), fontsize=9); ax.tick_params(axis="x", labelsize=8)
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", mfc="white", mec="k", label="précision–débit"), Line2D([0], [0], marker="o", ls="", color="k", label="précision–débit–temps–énergie")],
              fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    _save(fig, P, "F8_pareto_non_dominance", t)

def _style_unique(codecs):
    """Couleur et marqueur distincts même au-delà de 8 codecs."""
    return {c: (PAL[i % len(PAL)], MRK[(i + i // len(PAL)) % len(MRK)]) for i, c in enumerate(sorted(codecs))}

def fig_presets(cfg, d):
    """F9 : facteur « preset » (x264 / x265 : veryfast, medium, slow) — rétention d'AP et temps total en fonction du débit, médiane sur les séquences."""
    P = L.paths(cfg); d = d[d.codec.str.split("-").str[0].isin(["H264", "HEVC"])]
    if d.empty:
        return None
    fams = [f for f in ("H264", "HEVC") if (d.codec.str.split("-").str[0] == f).any()]; st = _style_unique(d.codec.unique())
    fig, axs = plt.subplots(2, len(fams), figsize=(4.6 * len(fams) + 1.8, 6.6), squeeze=False, constrained_layout=True); rows = []
    for j, f in enumerate(fams):
        for c in sorted(x for x in d.codec.unique() if x.split("-")[0] == f):
            g = d[d.codec == c].groupby("value").agg(kbps=("bitrate_kbps", "median"), ret=("ap_retention", "median"), ms=("time_total_ms_img", "median"), n=("sequence", "nunique")).reset_index().sort_values("kbps")
            for k, (col, ylab) in enumerate((("ret", "rétention d'AP50 (médiane)"), ("ms", "temps total (ms/image, médiane)"))):
                axs[k][j].plot(g.kbps, g[col], color=st[c][0], marker=st[c][1], ms=5, lw=1.2, label=c); axs[k][j].set_xscale("log"); axs[k][j].set_xlabel("débit (kb/s, échelle log)"); axs[k][j].set_ylabel(ylab)
            rows.append(g.assign(codec=c))
        axs[0][j].set_title({"H264": "x264 (CRF ; preset veryfast / medium / slow)", "HEVC": "x265 (CRF ; preset veryfast / medium / slow)"}[f], fontsize=9); axs[0][j].legend(frameon=False, fontsize=8)
        _plain_x(axs[0][j]); _plain_x(axs[1][j])
    fig.suptitle("Facteur preset : même CRF ≠ même débit ni même précision — comparer à débit comparable (analyse dans presets/)", fontsize=9)
    _save(fig, P, "F9_facteur_preset", pd.concat(rows, ignore_index=True)); return "F9"

def fig_posthoc(cfg, d):
    """F10 : sensibilité post-hoc — tous les points (encodeurs de référence + VCM-RS) ; marqueurs PLEINS = points confirmatoires (T10), CREUX = points ajoutés après T10 (post-hoc).
    Médiane sur les séquences ; à gauche rétention d'AP50 en fonction du débit, à droite en fonction du temps total."""
    P = L.paths(cfg); prim = cfg.get("PRIMARY") or {}
    if d.empty or not prim:
        return None
    def is_primary(c, v):
        return v in prim["CODECS"][c] if c in prim["CODECS"] else v in prim["VCMRS_QUALITIES"]
    st = _style_unique(d.codec.unique()); fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.6), constrained_layout=True); rows = []
    for c in sorted(d.codec.unique()):
        g = d[d.codec == c].groupby("value").agg(kbps=("bitrate_kbps", "median"), ret=("ap_retention", "median"), ms=("time_total_ms_img", "median"), n=("sequence", "nunique")).reset_index().sort_values("kbps")
        g["statut"] = ["confirmatoire" if is_primary(c, v) else "post-hoc" for v in g.value]; col, mk = st[c]
        for k, (xcol, xlab) in enumerate((("kbps", "débit (kb/s, échelle log)"), ("ms", "temps total (ms/image, échelle log)"))):
            axs[k].plot(g[xcol], g.ret, color=col, lw=1.0, alpha=0.6, label=c)
            for stat, filled in (("confirmatoire", True), ("post-hoc", False)):
                h = g[g.statut == stat]
                if len(h): axs[k].plot(h[xcol], h.ret, ls="", marker=mk, ms=6, color=col, mfc=col if filled else "white", mew=1.4)
            axs[k].set_xscale("log"); axs[k].set_xlabel(xlab); axs[k].set_ylabel("rétention d'AP50 (médiane)")
        rows.append(g.assign(codec=c))
    for ax in axs:                         # graduations lisibles même si la plage couvre moins d'une décade
        ax.xaxis.set_major_formatter(matplotlib.ticker.LogFormatter(minor_thresholds=(2, 0.4))); ax.xaxis.set_minor_formatter(matplotlib.ticker.LogFormatter(minor_thresholds=(2, 0.4)))
    axs[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("Sensibilité post-hoc : marqueurs pleins = points confirmatoires (T10), creux = points ajoutés après T10", fontsize=9)
    _save(fig, P, "F10_sensibilite_post_hoc", pd.concat(rows, ignore_index=True)); return "F10"

def make_all(cfg, cfg_df):
    P = L.paths(cfg); made = []
    fig_ap_vs_rate(cfg_df, P); made.append("F1")
    fig_cost_vs_ap(cfg_df, P, "e_total_j_img", "énergie totale (J/image, ESTIMÉE)", "F2_retention_vs_energie"); fig_cost_vs_ap(cfg_df, P, "time_total_ms_img", "temps total (ms/image)", "F3_retention_vs_temps")
    fl = P.results / "winner_flips_summary.csv"
    if fl.exists():
        fig_flips(fl, P)
    fig_time_stack(cfg_df, P)
    fig_quality_vs_rate(cfg_df, P)
    fig_cost_vs_ap(cfg_df, P, "enc_m_total_j_img", "énergie d'encodage (J/image, ESTIMÉE : GPU net mesuré + CPU modélisé)", "F7_retention_vs_energie_encodage")
    fig_pareto(cfg_df, P)
    for _f in (fig_ap_by_setting, fig_source_ap50, fig_energy_stage):      # V12 : figures ajoutées ; une erreur n'arrête pas les autres
        try:
            _f(cfg_df, P)
        except Exception as e:
            print(f"figure {_f.__name__} non produite : {e!r}"[:200])
    return sorted(p.name for p in P.figures.glob("*.png"))


# ═════════════════════════════════════════════ V12 : figures ajoutées (demande de la responsable du projet)
def table_ap_by_setting(df):
    """Précision PAR RÉGLAGE (CRF / qualité) et par encodeur : débit médian, AP50 compressé moyen et médian, rétention médiane / min / max sur les séquences.
    (T10 n'avait aucun tableau où le réglage figure à côté de la précision.)"""
    need = ["codec", "value", "bitrate_kbps", "ap50_gt", "ap_retention"]
    if not all(c in df for c in need):
        return None
    g = df.groupby(["codec", "value"]).agg(n_sequences=("sequence", "nunique"), debit_median_kbps=("bitrate_kbps", "median"), ap50_moyen=("ap50_gt", "mean"),
                                           ap50_median=("ap50_gt", "median"), retention_mediane=("ap_retention", "median"), retention_min=("ap_retention", "min"),
                                           retention_max=("ap_retention", "max"), n_retention_sup_1=("ap_retention", lambda s: int((s > 1).sum()))).reset_index()
    return g.round(4)

def fig_ap_by_setting(df, P):
    t = table_ap_by_setting(df)
    if t is None:
        return
    st = _style(t.codec.unique())
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    for ax, col, lab in ((axs[0], "ap50_median", "AP50 médian sur les séquences"), (axs[1], "retention_mediane", "rétention médiane (AP50 compressé / AP50 source)")):
        for c, g in t.groupby("codec"):
            g = g.sort_values("debit_median_kbps"); ax.plot(g.debit_median_kbps, g[col], color=st[c][0], marker=st[c][1], ms=5, lw=1.2, label=c)
            for _, r in g.iterrows():
                ax.annotate(f"{int(r.value)}", (r.debit_median_kbps, r[col]), textcoords="offset points", xytext=(4, 4), fontsize=6.5, color=st[c][0])
        ax.set_xscale("log"); _plain_x(ax); ax.set_xlabel("débit médian (kb/s, échelle log)", fontsize=9); ax.set_ylabel(lab, fontsize=9); ax.tick_params(labelsize=8)
    axs[1].axhline(1.0, color="grey", ls=":", lw=1)
    axs[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Précision par réglage (CRF ou qualité, indiqué près de chaque point) et par encodeur", fontsize=10)
    _save(fig, P, "F11_ap50_par_reglage", t)

def fig_source_ap50(df, P):
    if "ap50_ref_source" not in df or "sequence" not in df:
        return
    s = df.groupby("sequence").ap50_ref_source.first().sort_values()
    fig, ax = plt.subplots(figsize=(7.0, 3.6), constrained_layout=True)
    ax.plot(range(len(s)), s.values, "o", color=PAL[0]); ax.axhline(float(np.median(s.values)), color="grey", ls=":", lw=1, label=f"médiane = {np.median(s.values):.3f}")
    ax.set_xticks(range(len(s))); ax.set_xticklabels([_short_seq(x)[-9:] for x in s.index], rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("AP50 de la source (non compressée)", fontsize=9); ax.tick_params(axis="y", labelsize=8); ax.set_ylim(0, max(0.05, float(s.max()) * 1.1))
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title(f"Détecteur sur la source : {int((s < 0.10).sum())} séquences < 0,10 ; {int((s < 0.20).sum())} < 0,20 (sur {len(s)})", fontsize=9, loc="left")
    _save(fig, P, "F12_ap50_source_par_sequence", s.rename("ap50_source").reset_index())

def fig_energy_stage(df, P):
    need = ["enc_m_total_j_img", "dec_m_total_j_img", "inf_m_total_j", "n_frames"]
    if not all(c in df for c in need):
        return
    d = df.assign(det_j_img=df.inf_m_total_j / df.n_frames)
    by_codec = d.groupby("codec")[["enc_m_total_j_img", "dec_m_total_j_img", "det_j_img"]].median()
    fig, ax = plt.subplots(figsize=(7.0, 4.0), constrained_layout=True); x = np.arange(len(by_codec)); w = 0.26
    for j, (col, lab, colr) in enumerate((("enc_m_total_j_img", "encodage", PAL[0]), ("dec_m_total_j_img", "décodage", PAL[2]), ("det_j_img", "détection", PAL[1]))):
        ax.bar(x + (j - 1) * w, by_codec[col].clip(lower=1e-4), w, label=lab, color=colr)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(by_codec.index, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("énergie par image, J (ESTIMÉE : GPU net mesuré + CPU modélisé)\nmédiane de toutes les configurations, échelle log", fontsize=8.5); ax.tick_params(axis="y", labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), title="étape", title_fontsize=8)
    _save(fig, P, "F13_energie_par_etape", d.groupby(["codec", "value"])[["enc_m_total_j_img", "dec_m_total_j_img", "det_j_img"]].median().reset_index())
