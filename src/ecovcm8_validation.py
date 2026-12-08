"""ecovcm8_validation.py — contrôles de validité AVANT toute interprétation (statuts de la mission : CONFIRMÉ / INFIRMÉ / NON VÉRIFIÉ / VALIDÉ SCIENTIFIQUEMENT).
Aucun seuil n'est choisi ici après avoir vu des résultats : les critères sont dans docs/PREREGISTRATION_V8.md (écrits avant calcul)."""
from __future__ import annotations
import json
import numpy as np, pandas as pd
import ecovcm8_lib as L

AP_TOL_PYCOCO = 0.02      # critère PROPOSÉ (à valider par le groupe avant calcul) : écart absolu moyen par classe ≤ 0,02

def protocol_checks(cfg, cfg_df):
    """Même détecteur, mêmes prétraitements, mêmes images pour tous les encodeurs ; aucun encodeur absent d'une séquence. Retourne un tableau de contrôles (True/False)."""
    rows = []
    def add(name, ok, detail=""):
        rows.append({"controle": name, "resultat": "OK" if ok else "ÉCHEC", "detail": detail})
    add("un seul détecteur (signature) dans toutes les lignes", cfg_df.det_sig.nunique() == 1, f"signatures : {sorted(cfg_df.det_sig.unique())}")
    g = cfg_df.groupby("sequence")
    add("mêmes dimensions et nombre d'images pour tous les codecs d'une séquence", bool((g.width.nunique() == 1).all() and (g.height.nunique() == 1).all() and (g.n_frames.nunique() == 1).all()))
    add("images décodées = images sources", bool((cfg_df.frames_decoded == cfg_df.n_frames).all()) if "frames_decoded" in cfg_df else False)
    add("aucune image redimensionnée après décodage", bool(~cfg_df.get("resized_after_decode", pd.Series(False, index=cfg_df.index)).fillna(False).astype(bool).any()))
    miss = [c["name"] for c in cfg["CODECS"] if c["name"] not in set(cfg_df.codec)]
    add("tous les codecs de la grille ont au moins un résultat", not miss, f"manquants : {miss}")
    exp = sum(len(c["values"]) for c in cfg["CODECS"]) * len(cfg["SEQUENCE_NAMES"])
    got = len(cfg_df[cfg_df.encoder != "vcmrs"]); add("grille baseline complète", got == exp, f"{got}/{exp} configurations")
    add("débit principal = charge utile (<= conteneur)", bool((cfg_df.bitstream_bytes <= cfg_df.bitstream_bytes_container).all()))
    add("aucun contexte CUDA pendant les étapes codec", bool(~cfg_df.get("enc_cuda_ctx_in_main", pd.Series(False, index=cfg_df.index)).fillna(False).astype(bool).any()) if "enc_cuda_ctx_in_main" in cfg_df else True,
        "colonne absente : contrôle non applicable" if "enc_cuda_ctx_in_main" not in cfg_df else "")
    return pd.DataFrame(rows)

def ap50_vs_pycocotools(cfg, seq, tag=None):
    """AP50 maison vs pycocotools sur UNE séquence (mêmes détections, GT, régions ignorées). Différences DÉFINITIONNELLES attendues : interpolation (all-points vs 101 pts),
    appariement (argmax IoU vs meilleur non apparié), régions ignorées. Retourne un dict ; verdict par rapport à AP_TOL_PYCOCO (critère proposé)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    tag = tag or f"ref_source_yuv_{seq}"
    fids, preds = L.load_detections(cfg, tag); gt, ign = L.gt_to_eval(L.load_gt(cfg, seq), L.GT_MAP[cfg["CLASS_MODE"]]); pe = L.preds_to_eval(dict(zip(fids, preds)), L.PRED_MAP[cfg["CLASS_MODE"]])
    mine = L.evaluate(pe, gt, ign, cfg["AP_IOU_THRESHOLDS"], cfg["IGNORE_IOA"])
    labels = sorted({l for o in gt.values() for l, _ in o}); lid = {l: i + 1 for i, l in enumerate(labels)}; images, anns, dets, k = [], [], [], 1
    man = L.load_manifest(cfg, seq); Wd, Hd = int(man.width.iloc[0]), int(man.height.iloc[0])
    for fid in sorted(gt):
        images.append({"id": fid, "width": Wd, "height": Hd})
        for lab, (x1, y1, x2, y2) in gt[fid]:
            anns.append({"id": k, "image_id": fid, "category_id": lid[lab], "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0}); k += 1
        igb = np.array(ign.get(fid, []), float).reshape(-1, 4)
        for lab, s, (x1, y1, x2, y2) in pe[fid]:
            if lab not in lid:
                continue
            if len(igb) and L._iou([[x1, y1, x2, y2]], igb)[1].max() >= cfg["IGNORE_IOA"]:
                continue
            dets.append({"image_id": fid, "category_id": lid[lab], "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    gtc = COCO(); gtc.dataset = {"images": images, "annotations": anns, "categories": [{"id": i, "name": l} for l, i in lid.items()]}; gtc.createIndex()
    E = COCOeval(gtc, gtc.loadRes(dets), "bbox"); E.params.maxDets = [1, 10, 300]; E.params.areaRng = [[0, 1e10]]; E.params.areaRngLbl = ["all"]; E.evaluate(); E.accumulate()
    pr = E.eval["precision"][0, :, :, 0, -1]
    coco = {l: float(np.mean(pr[:, lid[l] - 1][pr[:, lid[l] - 1] > -1])) if (pr[:, lid[l] - 1] > -1).any() else 0.0 for l in labels}
    per = {l: {"maison": mine["ap50_per_class"].get(l), "coco": coco[l], "ecart_abs": abs((mine["ap50_per_class"].get(l) or 0) - coco[l])} for l in labels}
    mean_gap = float(np.mean([v["ecart_abs"] for v in per.values()])) if per else float("nan")
    return {"sequence": seq, "tag": tag, "ap50_maison": mine["ap50"], "ap50_coco_moyenne_classes": float(np.mean(list(coco.values()))) if coco else float("nan"), "par_classe": per,
            "ecart_abs_moyen_par_classe": mean_gap, "critere_propose": AP_TOL_PYCOCO,
            "verdict": "dans le critère proposé" if mean_gap <= AP_TOL_PYCOCO else "AU-DELÀ du critère proposé : documenter la différence de définition dans l'article"}

def v7_crosscheck(cfg_df, v7_csv, ap_tol=0.01):
    """Compare V8 à V7 sur les points communs (séquence, codec, valeur) : AP50 (même détecteur/versions → attendu quasi identique), débit (conteneur V7 vs charge utile V8 :
    écart attendu pour AV1 seulement). Écarts non expliqués = alerte (versions FFmpeg / torch différentes ?). Rien n'est corrigé automatiquement."""
    v7 = pd.read_csv(v7_csv); v7 = v7[v7.codec.isin(["H264", "HEVC", "AV1_SVT"])][["sequence", "codec", "value", "ap50_gt", "bitrate_kbps", "bitstream_bytes"]].rename(columns=lambda c: c if c in ("sequence", "codec", "value") else c + "_v7")
    j = cfg_df.merge(v7, on=["sequence", "codec", "value"], how="inner")
    if j.empty:
        return pd.DataFrame([{"resultat": "NON VÉRIFIÉ : aucun point commun avec V7"}])
    j["d_ap50"] = j.ap50_gt - j.ap50_gt_v7; j["d_bytes"] = j.bitstream_bytes - j.bitstream_bytes_v7; j["d_bytes_container"] = j.bitstream_bytes_container - j.bitstream_bytes_v7
    t = j.groupby("codec").agg(n=("d_ap50", "size"), d_ap50_abs_max=("d_ap50", lambda s: s.abs().max()), d_ap50_abs_med=("d_ap50", lambda s: s.abs().median()),
                               bytes_identiques_conteneur=("d_bytes_container", lambda s: float((s == 0).mean())), bytes_identiques_charge_utile=("d_bytes", lambda s: float((s == 0).mean()))).reset_index()
    t["verdict_ap"] = np.where(t.d_ap50_abs_max <= ap_tol, f"écart max <= {ap_tol}", f"écart max > {ap_tol} : à expliquer")
    return t
