"""ecovcm8_analysis.py — consolidation et analyse V8. Lit UNIQUEMENT les JSONL / CSV bruts de results/ ; ne rejoue rien.

Règles (voir docs/PREREGISTRATION_V8.md) :
  * unité statistique = la SÉQUENCE (n=7) : les intervalles sont des bootstraps sur les séquences, jamais sur les images ;
  * iso-débit : interpolation LINÉAIRE en log-débit, aucune extrapolation (NaN + statut) ; BD-rate : PCHIP de log-débit en fonction de l'AP (convention BD) ;
  * le tableau par répétition (runs_by_rep.csv) est conservé tel quel ; les agrégats (médiane des répétitions) viennent EN PLUS, jamais à la place ;
  * énergie : GPU net MESURÉ + CPU MODÉLISÉ (secondes-CPU × W/cœur) = ESTIMATION ; bornes ×0,5 / ×1,5 sur la partie CPU ; aucune valeur inventée (NaN si absente).
"""
from __future__ import annotations
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
import ecovcm8_lib as L

_trapz = getattr(np, "trapezoid", None) or np.trapz
MET = ("ap50_gt", "bitrate_kbps", "time_total_ms_img", "time_codec_ms_img", "e_total_j_img", "e_codec_j_img")


# ═════════════════════════ consolidation
def _jl(path, h):
    rows = [r for r in L.read_jsonl(path) if r.get("exp_hash") == h or h is None]
    return pd.DataFrame(rows) if rows else pd.DataFrame()

def in_grid(cfg, run_ids):
    """Vrai pour les run_id dont (codec, preset, valeur) figure dans la grille du profil courant (écarte les restes d'un autre profil)."""
    ok = set()
    seqs = set(cfg["SEQUENCE_NAMES"])
    for c in cfg["CODECS"]:
        for s in seqs:
            for v in c["values"]:
                ok.add(L.run_id(s, c, v, cfg))
    vc = cfg["VCMRS"]
    import ecovcm8_runs as R
    for lv in list(vc.get("LEVELS") or []) + list(vc.get("COMBINED_LEVELS") or []):
        c = R.vcmrs_codec(lv, vc["QUALITIES"])
        for s in seqs:
            for v in c["values"]:
                ok.add(L.run_id(s, c, v, cfg))
    return [r in ok for r in run_ids]

def consolidate(cfg, write=True):
    """Construit (1) runs_by_rep.csv : une ligne par TÂCHE (configuration × répétition), énergie par étape ;
    (2) benchmark_v8.csv : une ligne par CONFIGURATION (médiane des répétitions pour temps et énergie, détection unique). Retourne (by_rep, by_cfg)."""
    P = L.paths(cfg); h = L.exp_hash(cfg)
    enc, dec = _jl(P.results / "stage_encode.jsonl", h), _jl(P.results / "stage_decode.jsonl", h)
    det, q = _jl(P.results / "stage_detect.jsonl", h), _jl(P.results / "stage_quality.jsonl", h)
    if enc.empty or dec.empty or det.empty:
        raise RuntimeError("consolidation impossible : stage_encode / stage_decode / stage_detect vides pour cette empreinte")
    enc = enc.drop_duplicates("key", keep="last"); dec = dec.drop_duplicates("key", keep="last"); det = det.drop_duplicates("run_id", keep="last")
    by_rep = enc.merge(dec.drop(columns=["exp_hash", "run_id", "rep", "ts", "cuda_ctx_in_main"], errors="ignore"), on="key", how="inner", validate="1:1")
    by_rep = by_rep[in_grid(cfg, by_rep.run_id)].copy()
    n = by_rep.n_frames.astype(float)
    for stage in ("enc", "dec"):
        by_rep[f"{stage}_ms_img"] = 1000 * by_rep[f"{stage}_s"] / n
        for suf in ("m_total_j", "m_total_lo_j", "m_total_hi_j", "m_gpu_net_j", "m_cpu_model_j"):
            c = f"{stage}_{suf}"
            if c in by_rep:
                by_rep[f"{stage}_{suf.replace('_j', '_j_img')}"] = by_rep[c] / n
    if write:
        by_rep.drop(columns=["cmd", "patches", "bitstream_files"], errors="ignore").to_csv(P.results / "runs_by_rep.csv", index=False)
    # agrégation par configuration : médiane des répétitions (temps, énergie), 1re valeur pour ce qui est déterministe
    num = [c for c in by_rep.columns if c.startswith(("enc_", "dec_")) and by_rep[c].dtype.kind in "fi" and not c.endswith(("_k_replays", "_samples"))]
    agg = by_rep.groupby("run_id")[num].median(numeric_only=True)
    agg["n_reps"] = by_rep.groupby("run_id").size()
    for c in ("enc_s", "dec_s"):
        agg[f"{c}_cv_pct"] = by_rep.groupby("run_id")[c].apply(lambda s: 100 * s.std(ddof=0) / s.mean() if len(s) > 1 and s.mean() > 0 else np.nan)
    keep = ["config_id", "sequence", "codec", "encoder", "family", "preset", "param", "value", "n_frames", "fps", "width", "height", "bitstream_bytes", "bitstream_bytes_container",
            "bits", "bitrate_kbps", "bitrate_kbps_container", "bits_per_pixel", "tag", "frames_decoded", "resized_after_decode", "decoded_yuv_format"]
    first = by_rep.sort_values("rep").groupby("run_id").first()[[c for c in keep if c in by_rep]]
    cfg_df = first.join(agg).reset_index()
    cfg_df = cfg_df.merge(det.drop(columns=["exp_hash", "key", "ts", "cuda_ctx_in_main"], errors="ignore"), on="run_id", how="inner", validate="1:1")
    if not q.empty:
        cfg_df = cfg_df.merge(q.drop_duplicates("run_id", keep="last")[["run_id", "psnr_y_db", "psnr_y_min_db", "ssim_y"]], on="run_id", how="left")
    nn = cfg_df.n_frames.astype(float)
    cfg_df["time_codec_ms_img"] = cfg_df.enc_ms_img + cfg_df.dec_ms_img
    cfg_df["time_total_ms_img"] = cfg_df.time_codec_ms_img + 1000 * cfg_df.inf_s / nn
    for tag, suf in (("", "m_total_j_img"), ("_lo", "m_total_lo_j_img"), ("_hi", "m_total_hi_j_img")):
        e_enc, e_dec = cfg_df.get(f"enc_{suf}"), cfg_df.get(f"dec_{suf}")
        inf = cfg_df.get(f"inf_{suf.replace('_img', '')}")
        if e_enc is not None and e_dec is not None:
            cfg_df[f"e_codec_j_img{tag}"] = e_enc + e_dec
            if inf is not None:
                cfg_df[f"e_total_j_img{tag}"] = cfg_df[f"e_codec_j_img{tag}"] + inf / nn
    # précision de la source (référence) : pseudo-GT et AP source sur images sans codec
    ref = _jl(P.results / "stage_reference.jsonl", h)
    if not ref.empty:
        r = ref[ref.kind == "source_yuv"].drop_duplicates("sequence", keep="last").set_index("sequence").ap50_gt.rename("ap50_ref_source")
        ro = ref[ref.kind == "original_png"].drop_duplicates("sequence", keep="last").set_index("sequence").ap50_gt.rename("ap50_ref_original")
        cfg_df = cfg_df.merge(r, left_on="sequence", right_index=True, how="left").merge(ro, left_on="sequence", right_index=True, how="left")
        cfg_df["ap_retention"] = cfg_df.ap50_gt / cfg_df.ap50_ref_source
    if write:
        cfg_df.to_csv(P.results / "benchmark_v8.csv", index=False)
    return by_rep, cfg_df


# ═════════════════════════ contrôles de qualité des mesures (B1 et fenêtres)
def check_b1(by_rep, thr_w=2.0):
    """Critère B1 écrit avant calcul : pour les encodeurs CPU (FFmpeg), la puissance GPU NETTE moyenne pendant l'encodage doit être < thr_w watts.
    Retourne un tableau par codec : médiane (W), part des fenêtres sous le seuil, nombre de fenêtres, verdict. Nécessite enc_energy_measured."""
    d = by_rep[(by_rep.get("enc_energy_measured") == True) & (by_rep.encoder != "vcmrs")].copy()
    if d.empty or "enc_m_gpu_net_j" not in d:
        return pd.DataFrame([{"verdict": "NON VÉRIFIÉ : aucune fenêtre d'énergie baseline mesurée"}])
    d["gpu_net_w"] = d.enc_m_gpu_net_j / d.enc_wall_s
    t = d.groupby("codec").gpu_net_w.agg(median_w="median", p90_w=lambda s: s.quantile(.9), n="count").reset_index()
    t["share_below_thr"] = d.groupby("codec").gpu_net_w.apply(lambda s: (s < thr_w).mean()).values
    t["thr_w"] = thr_w; t["verdict"] = np.where(t.median_w < thr_w, "B1 CORRIGÉ (net < seuil)", "B1 PERSISTE (net >= seuil)")
    return t

def window_quality(by_rep):
    """Part des fenêtres >= minimum demandé, par étape et par codec (B1/M-fenêtres)."""
    rows = []
    for st_ in ("enc", "dec"):
        c = f"{st_}_window_ge_min"
        if c in by_rep:
            g = by_rep.groupby("codec")[c].agg(["mean", "count"]).reset_index(); g["stage"] = st_; rows.append(g)
    return pd.concat(rows) if rows else pd.DataFrame()

def determinism_report(by_rep):
    d = by_rep[by_rep.get("deterministic").notna()] if "deterministic" in by_rep else pd.DataFrame()
    if d.empty:
        return pd.DataFrame([{"verdict": "NON VÉRIFIÉ : une seule répétition par configuration"}])
    return d.groupby("codec").deterministic.agg(["mean", "count"]).rename(columns={"mean": "share_identical_bitstream"}).reset_index()


# ═════════════════════════ courbes, iso-débit, iso-précision, BD-rate
def _curve(g, cols):
    return g.groupby("bitrate_kbps", as_index=False)[[c for c in cols if c in g]].median().sort_values("bitrate_kbps")

def interp_log(x_target, x, y):
    """Interpolation LINÉAIRE en log-débit ; NaN hors de [min,max] observé (aucune extrapolation)."""
    x = np.asarray(x, float); y = np.asarray(y, float); ok = ~np.isnan(y)
    if ok.sum() < 2 or not (x[ok].min() <= x_target <= x[ok].max()):
        return np.nan
    return float(np.interp(np.log(x_target), np.log(x[ok]), y[ok]))

def iso_bitrate(df, budgets, metrics=("ap50_gt", "time_total_ms_img", "time_codec_ms_img", "e_total_j_img", "e_codec_j_img")):
    rows = []
    for (seq, codec), g in df.groupby(["sequence", "codec"]):
        c = _curve(g, metrics)
        for b in budgets:
            r = {"sequence": seq, "codec": codec, "budget_kbps": b}
            for m in metrics:
                r[m] = interp_log(b, c.bitrate_kbps, c[m]) if m in c else np.nan
            r["statut"] = "ok" if not np.isnan(r["ap50_gt"]) else "hors_plage"
            rows.append(r)
    return pd.DataFrame(rows)

def common_budgets(df, n=5, codecs=None):
    """Débits communs à TOUS les codecs donnés, par séquence (log-espacés dans l'intersection des plages). Séquence sans intersection : absente (pas d'extrapolation)."""
    out = {}
    for seq, g in df.groupby("sequence"):
        gg = g[g.codec.isin(codecs)] if codecs else g
        if gg.codec.nunique() < 2:
            continue
        lo = gg.groupby("codec").bitrate_kbps.min().max(); hi = gg.groupby("codec").bitrate_kbps.max().min()
        if hi > lo:
            out[seq] = np.exp(np.linspace(np.log(lo), np.log(hi), n))
    return out

def iso_precision(df, targets=(0.8, 0.9, 0.95), metrics=("time_total_ms_img", "time_codec_ms_img", "e_total_j_img", "e_codec_j_img")):
    """Débit/temps/énergie minimaux pour atteindre τ × AP50 de la source. Statuts : ok / inatteignable / sous_plage / moins_de_2_points.
    Le coût est lu sur la courbe au débit trouvé (même interpolation linéaire en log-débit)."""
    rows = []
    for (seq, codec), g in df.groupby(["sequence", "codec"]):
        c = _curve(g, ("ap50_gt",) + tuple(metrics)).dropna(subset=["ap50_gt"]); src = g.ap50_ref_source.iloc[0]
        for t in targets:
            r = {"sequence": seq, "codec": codec, "cible": t, "ap_cible": t * src, "bitrate_kbps": np.nan, "statut": "ok", **{m: np.nan for m in metrics}}
            if len(c) < 2:
                r["statut"] = "moins_de_2_points"
            elif c.ap50_gt.max() < t * src:
                r["statut"] = "inatteignable"
            elif c.ap50_gt.iloc[np.argmin(c.bitrate_kbps.values)] >= t * src:
                r["statut"] = "sous_plage"
            else:
                x, y = c.bitrate_kbps.values, c.ap50_gt.values; i = int(np.argmax(y >= t * src)); x0, x1, y0, y1 = x[i - 1], x[i], y[i - 1], y[i]
                b = float(np.exp(np.log(x0) + (t * src - y0) / (y1 - y0) * (np.log(x1) - np.log(x0)))); r["bitrate_kbps"] = b
                for m in metrics:
                    if m in c:
                        r[m] = interp_log(b, x, c[m])
            rows.append(r)
    return pd.DataFrame(rows)

def bd_rate_ap(ref, test, min_points=4):
    """BD-rate (%) à AP50 égale : variation moyenne de débit de `test` vs `ref` sur la plage d'AP COMMUNE. Interpolation PCHIP de log-débit en fonction de l'AP.
    NaN + raison si < min_points par courbe, AP non strictement croissante avec le débit, ou plages disjointes."""
    from scipy.interpolate import PchipInterpolator
    out = {}
    for nm, g in (("ref", ref), ("test", test)):
        c = _curve(g, ("ap50_gt",)).dropna(subset=["ap50_gt"])
        if len(c) < min_points:
            return np.nan, f"{nm}: {len(c)} points < {min_points}"
        if not np.all(np.diff(c.ap50_gt.values) > 0):
            return np.nan, f"{nm}: AP non monotone avec le débit"
        out[nm] = (c.ap50_gt.values, np.log(c.bitrate_kbps.values))
    lo = max(out["ref"][0].min(), out["test"][0].min()); hi = min(out["ref"][0].max(), out["test"][0].max())
    if hi <= lo:
        return np.nan, "plages d'AP disjointes"
    a = np.linspace(lo, hi, 200); d = PchipInterpolator(*out["test"])(a) - PchipInterpolator(*out["ref"])(a)
    return float((np.exp(_trapz(d, a) / (hi - lo)) - 1) * 100), f"ok (plage d'AP {lo:.3f}–{hi:.3f})"

def bd_rate_table(df, ref_codec, min_points=4):
    rows = []
    for seq, g in df.groupby("sequence"):
        if ref_codec not in set(g.codec):
            continue
        for codec in sorted(set(g.codec) - {ref_codec}):
            v, why = bd_rate_ap(g[g.codec == ref_codec], g[g.codec == codec], min_points)
            rows.append({"sequence": seq, "ref": ref_codec, "codec": codec, "bd_rate_pct": v, "statut": why})
    return pd.DataFrame(rows)


# ═════════════════════════ gagnants, inversions, Pareto
def winners(tab, key, cost, rate="bitrate_kbps"):
    """Par cellule (séquence × key) : gagnant « débit minimal » et gagnant « coût minimal » parmi les codecs valides (≥ 2)."""
    t = tab.dropna(subset=[rate, cost]); rows = []
    for (seq, k), g in t.groupby(["sequence", key]):
        if g.codec.nunique() >= 2:
            a, b = g.loc[g[rate].idxmin(), "codec"], g.loc[g[cost].idxmin(), "codec"]
            rows.append({"sequence": seq, key: k, "winner_rate": a, "winner_cost": b, "flip": a != b})
    return pd.DataFrame(rows)

def boot_seq(values_by_seq: pd.Series, B=10000, seed=2026, level=0.95):
    """Moyenne et IC bootstrap percentile, rééchantillonnage des SÉQUENCES. Retourne (moyenne, bas, haut, n_séquences)."""
    v = values_by_seq.dropna().values.astype(float)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan, 0)
    rng = np.random.default_rng(seed); m = [rng.choice(v, len(v)).mean() for _ in range(B)]
    a = (1 - level) / 2
    return (float(v.mean()), float(np.quantile(m, a)), float(np.quantile(m, 1 - a)), len(v))

def winner_flips(tab, key, cost, rate="bitrate_kbps", B=10000, seed=2026):
    w = winners(tab, key, cost, rate)
    if w.empty:
        return (np.nan, np.nan, np.nan, 0, 0)
    by = w.groupby("sequence").flip.mean(); m, lo, hi, n = boot_seq(by, B, seed)
    return (float(w.flip.mean()), lo, hi, int(len(w)), n)

def paired_test(by_seq_diff: pd.Series):
    """Test de Wilcoxon exact (apparié) sur les différences PAR SÉQUENCE. Avec n=7 la plus petite p bilatérale possible est 2/2^7 = 0,0156 : à citer."""
    from scipy.stats import wilcoxon
    d = by_seq_diff.dropna().values.astype(float); n = len(d)
    if n < 5 or np.all(d == 0):
        return {"n": n, "p": np.nan, "note": "n < 5 ou différences nulles : test non applicable"}
    r = wilcoxon(d, alternative="two-sided", method="exact" if n <= 25 else "auto")
    return {"n": n, "p": float(r.pvalue), "p_min_possible": 2 / 2 ** n, "note": "exact bilatéral"}

def pareto_mask(X):
    X = np.asarray(X, float); keep = np.ones(len(X), bool)
    for i in range(len(X)):
        if (np.all(X <= X[i], axis=1) & np.any(X < X[i], axis=1)).any():
            keep[i] = False
    return keep

def pareto_per_sequence(df, objectives, maximize=("ap50_gt",)):
    d = df.dropna(subset=list(objectives)).copy(); res = []
    for seq, g in d.groupby("sequence"):
        X = np.column_stack([(-g[o] if o in maximize else g[o]).values for o in objectives]); res.append(g.assign(non_domine=pareto_mask(X)))
    r = pd.concat(res); key = [k for k in ("codec", "param", "value") if k in r]
    return r.groupby(key).non_domine.agg(["mean", "sum", "count"]).rename(columns={"mean": "freq_non_dominance", "sum": "n_non_domine", "count": "n_sequences"}).reset_index()

def hypervolume_mc(points, ref_point, n=50000, seed=2026):
    P = np.asarray(points, float); lo = P.min(0); hi = np.asarray(ref_point, float); rng = np.random.default_rng(seed)
    S = lo + rng.random((n, P.shape[1])) * (hi - lo); dom = np.zeros(n, bool)
    for p in P:
        dom |= np.all(S >= p, axis=1)
    return float(dom.mean())


def preference_conditions(iso, content=None):
    """Tableau des conditions de préférence (consigne S6). Pour chaque séquence et chaque point de fonctionnement (cible de rétention d'AP50 atteinte par au moins 2 codecs),
    donne le codec préférable selon le débit (le plus bas) et selon chaque coût (temps total, temps codec, énergie totale et énergie codec — ESTIMÉES), et si le choix change quand le coût
    est intégré. Descripteurs de contenu joints (objets par image, taille médiane, part de pixels mobiles) à titre DESCRIPTIF : aucune relation causale n'est affirmée.
    La plateforme (une seule : Colab T4) n'est pas un facteur de ce tableau."""
    ok = iso[iso.statut == "ok"].copy(); rows = []
    costs = [c for c in ("time_total_ms_img", "time_codec_ms_img", "e_total_j_img", "e_codec_j_img") if c in ok]
    for (seq, cible), g in ok.groupby(["sequence", "cible"]):
        if g.codec.nunique() < 2:
            continue
        w_rate = g.loc[g.bitrate_kbps.idxmin(), "codec"]; row = {"sequence": seq, "cible_retention_ap": cible, "n_codecs_atteignant": int(g.codec.nunique()), "codec_debit_min": w_rate,
                                                                    "debit_min_kbps": float(g.bitrate_kbps.min())}
        for c in costs:
            w = g.loc[g[c].idxmin(), "codec"]; row[f"codec_{c}_min"] = w; row[f"choix_change_{c}"] = bool(w != w_rate)
        rows.append(row)
    t = pd.DataFrame(rows)
    if content is not None and len(t):
        keep = [c for c in ("sequence", "objets_par_image", "taille_med_px", "part_objets_lt16px", "part_pixels_mobiles", "flot_median_px") if c in content]
        t = t.merge(content[keep], on="sequence", how="left")
    return t


# ═════════════════════════ analyse complète (écrit des CSV ; aucun chiffre en dur)
def decide_H(fl):
    """Applique MÉCANIQUEMENT la règle écrite avant calcul (docs/PREREGISTRATION_V8.md §1) : H soutenue si, pour au moins un coût, la borne basse de l'IC95 % de la part
    d'inversions est > 0 ET, pour les coûts d'énergie, cela reste vrai avec le modèle CPU ×0,5 et ×1,5 ; non soutenue si toutes les bornes basses sont <= 0 ;
    inconclusive si < 4 séquences. Les chiffres viennent de winner_flips_summary.csv ; aucun seuil n'est choisi ici."""
    res = {}
    for d, g in (fl.groupby("definition") if len(fl) else []):
        g = g.set_index("cost"); n_seq = int(g.n_sequences.max()) if len(g) else 0; detail = {}
        for c in ("time_codec_ms_img", "time_total_ms_img", "e_codec_j_img", "e_total_j_img"):
            if c not in g.index:
                continue
            ok = bool(g.loc[c, "ci_lo"] > 0)
            if c.startswith("e_"):
                for t in ("_lo", "_hi"):
                    ok = ok and (c + t in g.index and bool(g.loc[c + t, "ci_lo"] > 0))
            detail[c] = {"flip_share": float(g.loc[c, "flip_share"]), "ci_lo": float(g.loc[c, "ci_lo"]), "ci_hi": float(g.loc[c, "ci_hi"]), "robuste_modele_cpu": ok if c.startswith("e_") else None, "critere_rempli": ok}
        verdict = "inconclusive (< 4 séquences)" if n_seq < 4 else ("soutenue" if any(v["critere_rempli"] for v in detail.values()) else "non soutenue")
        res[d] = {"n_sequences": n_seq, "n_cellules": int(g.n_cells.max()) if len(g) else 0, "verdict_H": verdict, "couts": detail}
    return {"regle": "docs/PREREGISTRATION_V8.md §1", "par_definition": res,
            "avertissement": "La règle est appliquée telle qu'écrite ; elle ne dit pas POURQUOI il y a inversion (un encodeur plus lent mais plus économe en débit en produit presque toujours). À interpréter avec cette limite."}

def run_analysis(cfg, cfg_df, by_rep, out_dir=None):
    out = Path(out_dir or L.paths(cfg).results); S = cfg["STATS"]; B, seed = S["bootstrap_B"], S["seed"]; written = {}
    def save(name, df):
        df.to_csv(out / name, index=False); written[name] = len(df)
    save("b1_check.csv", check_b1(by_rep, cfg["ENERGY"]["b1_acceptance_net_gpu_w"]))
    save("window_quality.csv", window_quality(by_rep)); save("determinism.csv", determinism_report(by_rep))
    codecs = sorted(cfg_df.codec.unique()); ref = cfg.get("REFERENCE_CODEC", "H264")
    # iso-débit : débits communs par paire de codecs
    rows = []
    for a, b in itertools.combinations(codecs, 2):
        cb = common_budgets(cfg_df, 5, [a, b])
        for seq, bud in cb.items():
            tab = iso_bitrate(cfg_df[(cfg_df.sequence == seq) & cfg_df.codec.isin([a, b])], bud)
            for k, bb in enumerate(bud):
                ta, tb = tab[(tab.codec == a) & (tab.budget_kbps == bb)].iloc[0], tab[(tab.codec == b) & (tab.budget_kbps == bb)].iloc[0]
                rows.append({"sequence": seq, "a": a, "b": b, "budget_idx": k, "budget_kbps": bb, **{f"d_{m}": tb[m] - ta[m] for m in ("ap50_gt", "time_total_ms_img", "time_codec_ms_img", "e_total_j_img", "e_codec_j_img")}})
    pair = pd.DataFrame(rows); save("pairwise_iso_bitrate.csv", pair)
    srows = []
    if not pair.empty:
        for (a, b), g in pair.groupby(["a", "b"]):
            for m in [c for c in pair.columns if c.startswith("d_")]:
                by = g.groupby("sequence")[m].mean(); mean, lo, hi, n = boot_seq(by, B, seed); tt = paired_test(by)
                srows.append({"a": a, "b": b, "metric": m, "mean_diff_b_minus_a": mean, "ci_lo": lo, "ci_hi": hi, "n_sequences": n, "wilcoxon_p": tt["p"], "p_min_possible": tt.get("p_min_possible")})
    save("pairwise_summary.csv", pd.DataFrame(srows))
    # iso-précision
    base_m = ("time_total_ms_img", "time_codec_ms_img", "e_total_j_img", "e_codec_j_img")
    sens_m = tuple(f"{m}{t}" for m in ("e_total_j_img", "e_codec_j_img") for t in ("_lo", "_hi") if f"{m}{t}" in cfg_df)   # modèle CPU ×0,5 (_lo) et ×1,5 (_hi)
    all_cost = base_m + sens_m
    ip = iso_precision(cfg_df, metrics=all_cost); save("iso_precision.csv", ip)
    save("iso_precision_status.csv", ip.groupby(["codec", "cible", "statut"]).size().rename("n").reset_index())
    # inversions de gagnant (débit minimal vs coût minimal), pour chaque définition de coût et sensibilité CPU
    frows = []
    ip_ok = ip[ip.statut == "ok"]
    for cost in all_cost:
        if cost in ip_ok and ip_ok[cost].notna().any():
            m, lo, hi, nc, ns = winner_flips(ip_ok, "cible", cost, B=B, seed=seed)
            frows.append({"definition": "iso-precision", "cost": cost, "flip_share": m, "ci_lo": lo, "ci_hi": hi, "n_cells": nc, "n_sequences": ns})
    if not pair.empty:
        bud_tabs = []
        for seq, bud in common_budgets(cfg_df, 5).items():
            t = iso_bitrate(cfg_df[cfg_df.sequence == seq], bud, metrics=("ap50_gt",) + all_cost); t["budget_idx"] = t.groupby("codec").cumcount(); bud_tabs.append(t)
        if bud_tabs:
            bt = pd.concat(bud_tabs).rename(columns={"budget_kbps": "bitrate_kbps"}); bt = bt[bt.statut == "ok"]
            for cost in all_cost:
                if cost in bt and bt[cost].notna().any():
                    m, lo, hi, nc, ns = winner_flips(bt, "budget_idx", cost, B=B, seed=seed)
                    frows.append({"definition": "iso-debit (débits communs à tous les codecs)", "cost": cost, "flip_share": m, "ci_lo": lo, "ci_hi": hi, "n_cells": nc, "n_sequences": ns})
    fl = pd.DataFrame(frows); save("winner_flips_summary.csv", fl)
    decision = decide_H(fl); (out / "decision_H.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False)); written["decision_H.json"] = len(decision["par_definition"])
    # BD-rate (si grille assez fournie)
    save("bd_rate.csv", bd_rate_table(cfg_df, ref, S["bdrate_min_points"]))
    # Pareto par séquence
    for name, obj in (("pareto_ap_rate_time", ["ap50_gt", "bitrate_kbps", "time_total_ms_img"]), ("pareto_ap_rate_energy", ["ap50_gt", "bitrate_kbps", "e_total_j_img"]),
                      ("pareto_ap_rate", ["ap50_gt", "bitrate_kbps"])):
        if all(o in cfg_df for o in obj):
            save(f"{name}.csv", pareto_per_sequence(cfg_df, obj))
    # V10 : consigne S6 « solutions non dominées selon précision–débit–temps–énergie » : Pareto à 4 objectifs (énergie ESTIMÉE) + tableau des conditions de préférence
    obj4 = ["ap50_gt", "bitrate_kbps", "time_total_ms_img", "e_total_j_img"]
    if all(o in cfg_df for o in obj4):
        save("pareto_ap_rate_time_energy.csv", pareto_per_sequence(cfg_df, obj4))
    iso_f = out / "iso_precision.csv"
    if iso_f.exists():
        cdesc = out / "content_descriptors_v8.csv"
        save("preference_conditions.csv", preference_conditions(pd.read_csv(iso_f), pd.read_csv(cdesc) if cdesc.exists() else None))
    return written
