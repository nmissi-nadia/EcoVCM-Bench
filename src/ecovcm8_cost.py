"""ecovcm8_cost.py — chiffrage d'un profil AVANT toute exécution. Aucune exécution : arithmétique sur des constantes dont la provenance est affichée.

Constantes : durées moyennes MESURÉES en V7 (configs/cost_constants_v7.json, avec empreinte du fichier source). Tout le reste (surcoût de lancement
d'un processus, chargement du détecteur, installation VCM-RS, nombre de sessions Colab) est SUPPOSÉ et marqué comme tel dans le résultat.
Le chiffrage donne des HEURES DE CALCUL, pas des euros : le prix de l'unité Colab dépend de l'abonnement du groupe (non connu ici).
"""
from __future__ import annotations
import json, math
from pathlib import Path
import ecovcm8_lib as L
import ecovcm8_runs as R

ASSUMED = {"proc_overhead_s": 0.6, "warmup_runs": 1, "idle_measure_s_each": None, "detector_load_s": 20.0, "vcmrs_setup_min_first_time": 25.0,
           "vcmrs_extra_overhead_s": 8.0, "colab_session_usable_h": 4.0}
_NAME_MAP = {"H264": "H264", "HEVC": "HEVC", "AV1_SVT": "AV1_SVT", "VCMRS-VTM": "VCMRS-VTM", "VCMRS-combined": "VCMRS-combined"}

def load_constants(path=None):
    p = Path(path) if path else Path(__file__).resolve().parents[1] / "configs" / "cost_constants_v7.json"
    return json.loads(p.read_text(encoding="utf-8"))

def _base_name(name):
    return name.split("-")[0] if name.startswith(("H264-", "HEVC-")) else name

def estimate(cfg, const=None, selected=None):
    const = const or load_constants(); en = cfg["ENERGY"]; selected = selected or cfg["SEQUENCE_NAMES"]
    win_c, win_d = float(en["min_window_s_codec"]), float(en["min_window_s_detect"]); oh = ASSUMED["proc_overhead_s"]
    rows, tot = [], {"enc_s": 0.0, "dec_s": 0.0, "det_s": 0.0, "vcmrs_s": 0.0}
    n_enc_tasks = n_cfg = 0
    for codec in cfg["CODECS"]:
        enc_t = const["enc_s_mean"].get(_base_name(codec["name"]), const["enc_s_mean"]["HEVC"])
        dec_t = const["dec_s_mean"].get(_base_name(codec["name"]), const["dec_s_mean"]["HEVC"])
        for seq in selected:
            if codec.get("sequences") and seq not in codec["sequences"]:
                continue
            reps = len(R.reps_for(cfg, seq)); n_vals = len(codec["values"])
            e_w = (enc_t * (1 + ASSUMED["warmup_runs"]) + max(win_c, enc_t) + oh) if en["enabled"] else (enc_t * cfg["TIMING_ONLY_RUNS"] + oh)
            d_w = (dec_t * (1 + ASSUMED["warmup_runs"]) + max(win_c, dec_t) + oh) if en["enabled"] else (dec_t * cfg["TIMING_ONLY_RUNS"] + oh)
            dpng = dec_t + 2.0                                             # extraction PNG, une fois
            tot["enc_s"] += n_vals * reps * e_w; tot["dec_s"] += n_vals * (reps * d_w + dpng)
            n_enc_tasks += n_vals * reps; n_cfg += n_vals
    tot["det_s"] = n_cfg * ((max(win_d, const["detect_s_per_config_mean"]) + const["detect_s_per_config_mean"]) if en["enabled"] else const["detect_s_per_config_mean"]) + ASSUMED["detector_load_s"]
    vc = cfg["VCMRS"]; levels = list(vc.get("LEVELS") or []) + list(vc.get("COMBINED_LEVELS") or [])
    n_vc = 0
    for lv in levels:
        nm = "VCMRS-VTM" if lv == "inner_codec_only" else "VCMRS-combined"
        per = const["enc_s_mean"][nm] + const["dec_s_mean"][nm] + ASSUMED["vcmrs_extra_overhead_s"]
        n = len(selected) * len(vc["QUALITIES"]); n_vc += n; tot["vcmrs_s"] += n * per
        rep_n = int(vc.get("TIMING_REPEATS", 3)) - 1 if vc.get("TIMING_REPEATS") else 0   # répétitions 2..R sur TIMING_SEQS séquences, 1 qualité
        tot["vcmrs_s"] += rep_n * min(int(vc.get("TIMING_SEQS", 3)), len(selected)) * per
        n_vc += rep_n * min(int(vc.get("TIMING_SEQS", 3)), len(selected))
    n_idle = 2 + 4                                                       # nocuda début+fin, cuda début+fin, rechecks (borne)
    tot["idle_s"] = n_idle * float(en["idle_seconds"]) + 10 * float(en["recheck_seconds"])
    total_s = sum(tot.values())
    return {"profile": cfg["PROFILE"], "n_sequences": len(selected), "n_baseline_configs": n_cfg, "n_baseline_encode_tasks": n_enc_tasks, "n_vcmrs_runs_incl_repeats": n_vc,
            "seconds": {k: round(v) for k, v in tot.items()}, "total_hours": round(total_s / 3600, 2),
            "total_hours_baselines_only": round((tot["enc_s"] + tot["dec_s"] + tot["det_s"] + tot["idle_s"]) / 3600, 2),
            "total_hours_vcmrs_only": round(tot["vcmrs_s"] / 3600, 2),
            "sessions_colab_needed_if_4h": math.ceil(total_s / 3600 / ASSUMED["colab_session_usable_h"]),
            "vcmrs_first_time_setup_min": ASSUMED["vcmrs_setup_min_first_time"] if levels else 0,
            "provenance": {"measured_v7": {"file": const.get("source"), "sha256": const.get("sha256_benchmark_results_csv")},
                           "assumed": ASSUMED, "note": "Durées VCM-RS V7 = moyennes sur la grille V7 (QP 40) ; d'autres QP peuvent durer plus ou moins (SUPPOSÉ identique)."}}

def render(est) -> str:
    s = est["seconds"]
    return (f"Profil {est['profile']} : {est['n_baseline_configs']} configurations baseline ({est['n_baseline_encode_tasks']} tâches d'encodage avec répétitions), "
            f"{est['n_vcmrs_runs_incl_repeats']} exécutions VCM-RS.\n"
            f"  encodage {s['enc_s']/60:.0f} min | décodage {s['dec_s']/60:.0f} min | détection {s['det_s']/60:.0f} min | VCM-RS {s['vcmrs_s']/60:.0f} min | repos {s['idle_s']/60:.0f} min\n"
            f"  TOTAL {est['total_hours']} h de GPU T4 (baselines seules {est['total_hours_baselines_only']} h ; VCM-RS seul {est['total_hours_vcmrs_only']} h) "
            f"→ au moins {est['sessions_colab_needed_if_4h']} session(s) Colab de ~4 h (SUPPOSÉ). Installation VCM-RS la première fois : ~{est['vcmrs_first_time_setup_min']} min (SUPPOSÉ).")


# ───────────────────────── V10 : chiffrage du contrôle croisé CodeCarbon (phase « ccheck »)
def estimate_ccheck(cfg, const=None, window_s=20.0, reps=3):
    """Chiffrage du contrôle croisé CodeCarbon : 3 encodeurs CPU × `reps` fenêtres de `window_s` secondes. Durées d'encodage MESURÉES en V7 ; le reste est SUPPOSÉ."""
    const = const or load_constants(); oh = ASSUMED["proc_overhead_s"]; en = cfg["ENERGY"]; per = {}
    for nm in ("H264", "HEVC", "AV1_SVT"):
        t = const["enc_s_mean"][nm]; per[nm] = reps * (t * (1 + ASSUMED["warmup_runs"]) + window_s + oh)
    fixed = float(en["idle_seconds"]) + float(en["recheck_seconds"]) + 10.0 + 5.0       # repos début + repos fin + création de la source (SUPPOSÉ 10 s) + init CodeCarbon (SUPPOSÉ 5 s)
    core_s = sum(per.values()) + fixed
    return {"window_s": window_s, "reps": reps, "n_windows": 3 * reps, "seconds_core": round(core_s), "hours_core": round(core_s / 3600, 2),
            "minutes_session_incl_setup_supposed": round(core_s / 60 + 5), "provenance": "durées d'encodage MESURÉES en V7 ; surcoûts et 5 min d'installation/restauration SUPPOSÉS",
            "note": "Aucune génération de GPU lourde : le GPU n'est utilisé qu'au repos et pour lire son compteur. Colab gratuit : pas de coût en argent ; compte en temps de session."}

def render_ccheck(est) -> str:
    return (f"Contrôle croisé CodeCarbon : {est['n_windows']} fenêtres de {est['window_s']:g} s (3 encodeurs × {est['reps']} répétitions) → ≈ {est['seconds_core']/60:.1f} min de calcul "
            f"({est['hours_core']} h), ≈ {est['minutes_session_incl_setup_supposed']} min de session au total (SUPPOSÉ, installation et restauration incluses). {est['note']}")
