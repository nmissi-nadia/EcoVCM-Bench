"""ecovcm8_content.py — descripteurs de CONTENU par séquence (corrige M2, M3). Lecture seule des images de référence et des manifestes.
  * mouvement : flot optique de Farnebäck à 320×180 ; magnitude médiane, flot résiduel (mouvement global retiré), part de pixels mobiles ;
    LIMITE : le flot résiduel sépare mal la caméra du drone et les objets (compensation par la médiane = translation globale uniquement) ;
  * tailles/densités d'objets À LA RÉSOLUTION DE TRAVAIL, objets ÉVALUÉS seulement (flag==1 et classe mappée), sqrt(largeur×hauteur) en px ;
  * unité = séquence (n=7) : ces descripteurs servent à des corrélations EXPLORATOIRES (ρ de Spearman, n=7), jamais à une preuve de causalité."""
from __future__ import annotations
import numpy as np, pandas as pd
import ecovcm8_lib as L

def motion_descriptors(frames, size=(320, 180), step=1):
    import cv2
    g = [cv2.resize(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE), size, interpolation=cv2.INTER_AREA) for f in frames]
    mag, mag_res, moving, mad = [], [], [], []
    for a, b in zip(g[:-step], g[step:]):
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        m = np.linalg.norm(fl, axis=2); mag.append(float(np.median(m)))
        glob = np.median(fl.reshape(-1, 2), axis=0); res = np.linalg.norm(fl - glob, axis=2)
        mag_res.append(float(np.median(res))); moving.append(float((res > 0.5).mean())); mad.append(float(np.abs(a.astype(np.float32) - b).mean() / 255))
    return {"flot_median_px": float(np.median(mag)), "flot_residuel_median_px": float(np.median(mag_res)), "part_pixels_mobiles": float(np.mean(moving)), "diff_abs_moy": float(np.median(mad))}

def object_sizes(cfg):
    P = L.paths(cfg); gmap = L.GT_MAP[cfg["CLASS_MODE"]]; rows = []
    for f in sorted(P.manifest.glob("*_annotations_original.csv")):
        a = pd.read_csv(f)
        if a.empty:
            continue
        seq = a["seq"].iloc[0]; fr = pd.read_csv(P.manifest / f"{seq}_frames.csv"); n = len(fr)
        ev = a[(a.flag == 1) & a.category.isin(list(gmap))]
        w, h = ev.w * ev.scale_x, ev.h * ev.scale_y; s = np.sqrt(w * h)
        rows.append({"sequence": seq, "width_work": int(fr.width.iloc[0]), "height_work": int(fr.height.iloc[0]), "n_frames": n, "n_objets_evalues": len(ev), "objets_par_image": len(ev) / max(1, n),
                     "taille_med_px": float(s.median()), "taille_q10_px": float(s.quantile(.10)), "taille_q90_px": float(s.quantile(.90)), "part_objets_lt16px": float((s < 16).mean())})
    return pd.DataFrame(rows).set_index("sequence")

def content_table(cfg, write=True):
    P = L.paths(cfg); rows = {}
    for name in cfg["SEQUENCE_NAMES"]:
        fr = sorted((P.work / name / "ref_frames").glob("ref_*.png"))
        if len(fr) >= 2:
            rows[name] = motion_descriptors(fr)
    M = pd.DataFrame(rows).T; M.index.name = "sequence"; S = object_sizes(cfg); T = S.join(M, how="outer")
    if write:
        T.round(4).to_csv(P.results / "content_descriptors_v8.csv")
    return T

def content_correlations(cfg_df, content, metric="ap_retention", by="codec"):
    """ρ de Spearman (n = nombre de séquences) entre un descripteur de contenu et une métrique médiane par séquence et par codec. EXPLORATOIRE : p non corrigée,
    n=7 → |ρ| ≥ 0,79 pour p<0,05 (bilatéral, exact) ; à ne jamais présenter comme une preuve."""
    from scipy.stats import spearmanr
    m = cfg_df.groupby(["codec", "sequence"])[metric].median().reset_index(); rows = []
    for codec, g in m.groupby("codec"):
        j = g.set_index("sequence").join(content, how="inner")
        for col in content.columns:
            x = j[[metric, col]].dropna()
            if len(x) >= 5 and x[col].nunique() > 1 and x[metric].nunique() > 1:
                r = spearmanr(x[col], x[metric]); rows.append({"codec": codec, "descripteur": col, "metrique": metric, "rho": float(r.statistic), "p_non_corrigee": float(r.pvalue), "n": len(x)})
    return pd.DataFrame(rows)
