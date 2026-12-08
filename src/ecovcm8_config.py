"""ecovcm8_config.py — profils de configuration V8 (smoke / A_minimum / B_recommended / C_ambitious) et vérification des règles scientifiques.

Règles appliquées ICI (échec explicite, jamais silencieux) :
  * même détecteur et mêmes prétraitements pour tous les encodeurs (un seul bloc DETECTOR) ;
  * aucune équivalence CRF/QP/preset supposée : chaque grille est déclarée par encodeur, avec son paramètre natif ;
  * MAX_SIDE <= 640 (limite du cahier des charges S6) ;
  * toute grille marquée « calibrate »: true est un CANDIDAT : elle ne peut pas être utilisée en campagne tant que
    configs/calibration_decision.json ne l'a pas validée (check_ready_for_campaign) ;
  * l'unité statistique est la séquence (STATS.unit = "sequence").
Les chemins Colab sont injectés à l'exécution (build_config) ; les profils JSON de configs/ n'en contiennent aucun.
"""
from __future__ import annotations
import copy, json
from pathlib import Path

# Séquences VisDrone-VID val retenues en V7 (7 séquences). Ordre fixe = ordre du protocole.
SEQUENCES_V7 = ["uav0000268_05773_v", "uav0000182_00000_v", "uav0000086_00000_v", "uav0000305_00000_v",
                "uav0000117_02622_v", "uav0000339_00001_v", "uav0000137_00458_v"]

DETECTOR = {"MODEL_WEIGHTS": "models/yolov8n.pt", "CLASS_MODE": "coco", "IMGSZ": 640, "CONF": 0.001, "NMS_IOU": 0.50, "MAX_DET": 300,
            "USE_OPENVINO": False, "DEVICE_PREFERENCE": ["CUDA", "CPU"], "ALLOW_NPU": False, "DETECTOR_DEVICE": "auto",
            "AP_IOU_THRESHOLDS": [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95], "IGNORE_IOA": 0.5, "PSEUDO_GT_CONF": 0.25}

ENERGY = {"enabled": True, "idle_seconds": 30, "recheck_seconds": 10, "recheck_every_s": 600, "sample_interval": 0.1, "cpu_w_per_core": 8.0,
          "min_window_s_codec": 10.0, "min_window_s_detect": 5.0, "max_replays": 100, "energy_sequences": None,
          "use_codecarbon": False,            # CodeCarbon optionnel : comparaison V7 seulement, jamais pour conclure
          "b1_acceptance_net_gpu_w": 2.0}     # critère D2 : puissance GPU nette d'un encodeur CPU doit être < 2 W (rédigé avant calcul)

STATS = {"unit": "sequence", "bootstrap_B": 10000, "ci_level": 0.95, "seed": 2026, "interp": "linear_in_log_bitrate",
         "extrapolation": "forbidden", "bdrate_min_points": 4}

def _codecs(h264, hevc, av1, h264_presets=("medium",), hevc_presets=("medium",)):
    out = []
    for p in h264_presets:
        out.append({"name": "H264" if p == "medium" else f"H264-{p}", "encoder": "libx264", "family": "conventional_video_codec", "param": "crf", "values": list(h264), "preset": p})
    for p in hevc_presets:
        out.append({"name": "HEVC" if p == "medium" else f"HEVC-{p}", "encoder": "libx265", "family": "conventional_video_codec", "param": "crf", "values": list(hevc), "preset": p})
    out.append({"name": "AV1_SVT", "encoder": "libsvtav1", "family": "conventional_video_codec_optional", "param": "crf", "values": list(av1), "preset": "8", "extra": ["-svtav1-params", "lp=2"]})
    return out

# Grilles V7 (rappel exact) et grilles candidates V8. Les candidats sont « à calibrer » : choisis APRÈS un essai court (calibration) sur la
# partie DEV (séquences de développement), jamais sur le test final. Ils étendent la plage vers les faibles CRF pour atteindre l'iso-précision.
V7_GRID = dict(h264=[36, 40, 44, 48, 51], hevc=[36, 40, 44, 48, 51], av1=[54, 58, 63])
B_GRID_CANDIDATE = dict(h264=[24, 28, 32, 36, 40, 44, 48, 51], hevc=[24, 28, 32, 36, 40, 44, 48, 51], av1=[40, 46, 50, 54, 58, 63])

PROFILES = {
    "smoke": {
        "description": "Essai court de plomberie : 1 séquence, 8 images, 1 point par codec. Vérifie que tout tourne, ne produit AUCUN résultat scientifique.",
        "SEQUENCE_NAMES": [SEQUENCES_V7[0]], "FRAMES_PER_SEQ": 8, "CODECS": _codecs([40], [40], [58]),
        "REPS": {"main": 1, "extra_reps": 0, "extra_rep_sequences": []},
        "VCMRS": {"LEVELS": [], "QUALITIES": [], "COMBINED_LEVELS": []},
        "ENERGY": {"min_window_s_codec": 3.0, "min_window_s_detect": 2.0, "idle_seconds": 10},
        "scientific": False, "calibrate": False},
    "A_minimum": {
        "description": "Scénario A (repli) : protocole V7 inchangé (24 images, 7 séquences, mêmes grilles), énergie corrigée (repos par état, fenêtres >=10 s), "
                       "3 répétitions de baseline sur 3 séquences, VCM-RS à QP 40 comme en V7. Pas de BD-rate (grilles trop courtes), iso-débit et Pareto seulement.",
        "SEQUENCE_NAMES": SEQUENCES_V7, "FRAMES_PER_SEQ": 24, "CODECS": _codecs(**V7_GRID),
        "REPS": {"main": 1, "extra_reps": 2, "extra_rep_sequences": SEQUENCES_V7[:3]},
        "VCMRS": {"LEVELS": ["inner_codec_only"], "QUALITIES": [40], "COMBINED_LEVELS": ["combined_tools"], "TIMING_REPEATS": 3, "TIMING_SEQS": 3},
        "ENERGY": {}, "scientific": True, "calibrate": False},
    "B_recommended": {
        "description": "Scénario B (recommandé) : même protocole d'images que V7, grilles ÉTENDUES (calibrées avant campagne) pour atteindre l'iso-précision et "
                       "calculer BD-rate, QP VCM-RS multiples, 3 répétitions de baseline sur 3 séquences. Presets H.264/HEVC supplémentaires = option (profil C).",
        "SEQUENCE_NAMES": SEQUENCES_V7, "FRAMES_PER_SEQ": 24, "CODECS": _codecs(**B_GRID_CANDIDATE),
        "REPS": {"main": 1, "extra_reps": 2, "extra_rep_sequences": SEQUENCES_V7[:3]},
        "VCMRS": {"LEVELS": ["inner_codec_only"], "QUALITIES": [30, 35, 40, 45], "COMBINED_LEVELS": ["combined_tools"], "TIMING_REPEATS": 3, "TIMING_SEQS": 3},
        "ENERGY": {}, "scientific": True, "calibrate": True},
    "calibration_dev": {
        "description": "Calibration des grilles (AVANT campagne B) sur des séquences de DÉVELOPPEMENT hors des 7 séquences d'analyse. Grille large, énergie désactivée "
                       "(temps seul) : seul but = voir quelle plage de CRF/QP couvre quelle plage de débit et de rétention de précision. Ne produit aucun résultat de l'article.",
        "SEQUENCE_NAMES": [], "FRAMES_PER_SEQ": 24,
        "CODECS": _codecs(h264=[20, 24, 28, 32, 36, 40, 44, 48, 51], hevc=[20, 24, 28, 32, 36, 40, 44, 48, 51], av1=[30, 36, 42, 48, 54, 58, 63]),
        "REPS": {"main": 1, "extra_reps": 0, "extra_rep_sequences": []},
        "VCMRS": {"LEVELS": [], "QUALITIES": [], "COMBINED_LEVELS": []},
        "ENERGY": {"enabled": False}, "scientific": False, "calibrate": False, "dev_only": True},
    "C_ambitious": {
        "description": "Scénario C (non préparé en détail, hors délai du 8 décembre) : B + presets rapide/lent pour H.264/HEVC, plus de séquences et plateforme 2 (RAPL). "
                       "Défini ici pour mémoire ; exige décision du groupe, du encadrant et un nouveau chiffrage.",
        "SEQUENCE_NAMES": SEQUENCES_V7, "FRAMES_PER_SEQ": 24,
        "CODECS": _codecs(**B_GRID_CANDIDATE, h264_presets=("veryfast", "medium", "slow"), hevc_presets=("veryfast", "medium", "slow")),
        "REPS": {"main": 1, "extra_reps": 2, "extra_rep_sequences": SEQUENCES_V7},
        "VCMRS": {"LEVELS": ["inner_codec_only"], "QUALITIES": [27, 32, 37, 42, 47], "COMBINED_LEVELS": ["combined_tools"], "TIMING_REPEATS": 3, "TIMING_SEQS": 7},
        "ENERGY": {}, "scientific": True, "calibrate": True, "needs_group_decision": True},
}

VCMRS_DEFAULT = {
    "ARCHIVE": None, "BASE": "/content/vcmrs_clean_repo", "PREFER_DIR": None, "VENV": "/content/vcmrs_venv", "USE_CURRENT_PYTHON": True,
    "PIP_DEFAULT": ["nvidia-ml-py", "numpy<1.24", "bitstring==4.0.1", "lap==0.5.13", "cython_bbox==0.1.5", "opencv-python-headless", "pyyaml", "scipy",
                    "scikit-image", "tqdm", "pillow", "pandas", "matplotlib", "thop", "pycocotools"],
    "TORCH_SPEC": ["torch==2.1.2", "torchvision==0.16.2"], "TORCH_INDEX": "https://download.pytorch.org/whl/cu121",
    "LEVELS": [], "QUALITIES": [], "COMBINED_LEVELS": [], "TOOL_PAIRS": None, "ALLOW_RESIZE": False, "TIMEOUT_S": 3600, "MIN_PSNR_DB": 18.0,
    "TIMING_REPEATS": 3, "TIMING_SEQS": 3, "AUTO_INSTALL_MISSING": False, "JOBS": 2}

BASE = {"SPLIT": "val", "FFMPEG_EXE": None, "FFPROBE_EXE": None, "FFMPEG_BIN": None, "N_SEQUENCES": 7, "FRAME_STEP": 1, "START_OFFSET": 0, "MAX_SIDE": 640, "FPS": 30,
        "GOP_SIZE": None, "THREADS": 2, "TIMING_ONLY_RUNS": 3, "RAM_BUDGET_GB": 10.0, "RAM_HARD_LIMIT_GB": 11.5, "MIN_AVAILABLE_GB": 1.0, "RESUME": True,
        "KEEP_DECODED_FRAMES": False, "SEED": 2026, "N_MATCH_TARGETS": 5, "REFERENCE_CODEC": "H264"}


def build_config(profile: str, project_dir, dataset_root, vcmrs_archive=None, overrides: dict | None = None) -> dict:
    """Construit la configuration complète d'un profil. overrides : dict imbriqué fusionné (pour les essais, tracé dans la config)."""
    if profile not in PROFILES:
        raise KeyError(f"profil inconnu {profile!r} ; profils : {list(PROFILES)}")
    p = copy.deepcopy(PROFILES[profile]); cfg = copy.deepcopy(BASE)
    cfg.update(copy.deepcopy(DETECTOR))
    cfg["PROFILE"] = profile; cfg["PROFILE_DESCRIPTION"] = p["description"]; cfg["SCIENTIFIC"] = p["scientific"]; cfg["CALIBRATE"] = p["calibrate"]
    cfg["NEEDS_GROUP_DECISION"] = bool(p.get("needs_group_decision")); cfg["DEV_ONLY"] = bool(p.get("dev_only"))
    cfg["SEQUENCE_NAMES"] = p["SEQUENCE_NAMES"]; cfg["FRAMES_PER_SEQ"] = p["FRAMES_PER_SEQ"]; cfg["CODECS"] = p["CODECS"]; cfg["REPS"] = p["REPS"]
    cfg["DATASET_ROOT"] = str(dataset_root); cfg["PROJECT_DIR"] = str(project_dir)
    cfg["MODEL_WEIGHTS"] = str(Path(project_dir) / DETECTOR["MODEL_WEIGHTS"])
    en = copy.deepcopy(ENERGY); en.update(p.get("ENERGY") or {}); cfg["ENERGY"] = en
    vc = copy.deepcopy(VCMRS_DEFAULT); vc.update(p.get("VCMRS") or {}); vc["ARCHIVE"] = str(vcmrs_archive) if vcmrs_archive else None; cfg["VCMRS"] = vc
    cfg["STATS"] = copy.deepcopy(STATS)
    if overrides:
        _merge(cfg, overrides); cfg["OVERRIDES"] = overrides
    check_config(cfg)
    return cfg

def _merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v

def check_config(cfg: dict) -> None:
    """Lève ValueError si une règle scientifique est violée."""
    errs = []
    if cfg["MAX_SIDE"] > 640:
        errs.append("MAX_SIDE > 640 : interdit par le cahier des charges S6")
    if cfg["FRAMES_PER_SEQ"] < 1:
        errs.append("FRAMES_PER_SEQ < 1")
    if cfg["STATS"]["unit"] != "sequence":
        errs.append("l'unité statistique doit être la séquence")
    names = [c["name"] for c in cfg["CODECS"]]
    if len(names) != len(set(names)):
        errs.append("noms de codec en double (le preset doit figurer dans le nom si plusieurs presets sont utilisés)")
    for c in cfg["CODECS"]:
        if not c["values"] or c["values"] != sorted(set(c["values"])):
            errs.append(f"{c['name']} : valeurs vides ou non triées/uniques")
        if c["param"] not in ("crf", "qp", "quality"):
            errs.append(f"{c['name']} : paramètre natif inattendu {c['param']!r}")
    if cfg["SCIENTIFIC"] is False and cfg["FRAMES_PER_SEQ"] >= 24 and not cfg.get("DEV_ONLY"):
        errs.append("profil non scientifique avec protocole complet : incohérent")
    if cfg["SCIENTIFIC"] and set(cfg["SEQUENCE_NAMES"]) & set(cfg.get("DEV_SEQUENCES") or []):
        errs.append("une séquence de développement figure dans les séquences d'analyse (rien ne se choisit sur le test)")
    if cfg["SCIENTIFIC"] and not cfg["SEQUENCE_NAMES"]:
        errs.append("aucune séquence d'analyse")
    if errs:
        raise ValueError("Configuration invalide : " + " ; ".join(errs))

def check_ready_for_campaign(cfg: dict, project_dir) -> list[str]:
    """Retourne la liste des blocages avant une campagne (liste vide = prêt). Un profil à calibrer exige configs/calibration_decision.json
    signé par le groupe ; un profil C exige une décision explicite."""
    issues = []
    if cfg.get("NEEDS_GROUP_DECISION"):
        issues.append("profil C : décision du groupe et de l'encadrant requise (chiffrage et plateforme 2)")
    if cfg.get("CALIBRATE"):
        f = Path(project_dir) / "results" / "calibration_decision.json"
        if not f.exists():
            issues.append("grilles candidates non calibrées : results/calibration_decision.json absent (essai de calibration à faire et à valider)")
        else:
            d = json.loads(f.read_text(encoding="utf-8"))
            if not d.get("validated_by_group"):
                issues.append("calibration_decision.json présent mais « validated_by_group » n'est pas true")
    return issues

def save_profiles_json(out_dir) -> list[str]:
    """Écrit un JSON par profil (sans chemin machine) : traçabilité des profils. Ne s'applique jamais à une configuration existante."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True); written = []
    for name in PROFILES:
        c = build_config(name, "<PROJECT_DIR>", "<DATASET_ROOT>")
        f = out_dir / f"profile_{name}.json"
        if f.exists():
            raise FileExistsError(f"{f} existe : un profil gelé ne s'écrase pas (créer un nouveau nom)")
        f.write_text(json.dumps(c, indent=2, ensure_ascii=False, sort_keys=True), encoding="utf-8"); written.append(str(f))
    return written
