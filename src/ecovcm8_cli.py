"""ecovcm8_cli.py — une PHASE = un PROCESSUS indépendant (python ecovcm8_cli.py <phase> ...). Chaque phase relit la configuration et les JSONL sur disque,
journalise début/fin dans results/phase_log.jsonl, et se reprend automatiquement (clés déjà faites ignorées).

Pourquoi des processus séparés : (1) les phases codec (CPU) ne doivent JAMAIS s'exécuter dans un processus qui a un contexte CUDA (origine probable de B1) ;
(2) une cellule Colab qui échoue se corrige et se relance seule, sans état caché dans le kernel.

Phases : init, cost, prepare, dev-candidates, idle, encode, decode, vcmrs, vcmrs-repeat, reference, detect, quality, calibrate-report, consolidate, content, validate, provenance, analyze, status, d2.
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ecovcm8_lib as L
import ecovcm8_config as C


def _log(cfg, phase, status, extra=None):
    P = L.paths(cfg)
    L.append_jsonl(P.results / "phase_log.jsonl", {"phase": phase, "status": status, "ts": L.utc_now(), "exp_hash": L.exp_hash(cfg), "profile": cfg.get("PROFILE"), **(extra or {})})

def _tracker(cfg, probe):
    import ecovcm8_energy as EN
    en = cfg["ENERGY"]; P = L.paths(cfg)
    return EN.IdleTracker(probe, P.results / "idle_log.jsonl", seconds=en["idle_seconds"], recheck_seconds=en["recheck_seconds"], recheck_every_s=en["recheck_every_s"])

def _probe(cfg, tag):
    import ecovcm8_energy as EN
    en = cfg["ENERGY"]; P = L.paths(cfg)
    return EN.EnergyProbe(sample_interval=en["sample_interval"], cpu_w_per_core=en["cpu_w_per_core"], use_codecarbon=bool(en.get("use_codecarbon")),
                          samples_path=P.results / f"raw_energy_samples_{tag}.jsonl")

def _require_ready(cfg):
    """Refuse de lancer une phase de CAMPAGNE si des blocages scientifiques existent (profil B non calibré, profil C sans décision).
    Passer outre exige un acte explicite et tracé : variable d'environnement ECOVCM8_ACCEPT_BLOCKS=1 (journalisée), décidée par le groupe."""
    issues = C.check_ready_for_campaign(cfg, cfg["PROJECT_DIR"])
    if not issues: return
    if os.environ.get("ECOVCM8_ACCEPT_BLOCKS") == "1":
        _log(cfg, "campaign_guard", "overridden", {"issues": issues}); print("⚠ BLOCAGES ACCEPTÉS EXPLICITEMENT (ECOVCM8_ACCEPT_BLOCKS=1), à déclarer dans l'article :", issues); return
    raise SystemExit("⛔ Campagne refusée — blocages : " + " ; ".join(issues) + ". Corriger (calibration validée par le groupe) ou, par décision écrite du groupe, ECOVCM8_ACCEPT_BLOCKS=1 (limite à déclarer).")

def _selected(cfg):
    P = L.paths(cfg); names = cfg["SEQUENCE_NAMES"]
    miss = [n for n in names if not (P.manifest / f"{n}_frames.csv").exists()]
    if miss:
        raise RuntimeError(f"séquences non préparées : {miss} — lancer la phase « prepare » d'abord")
    return names

def _ff(cfg):
    return L.setup_ffmpeg(cfg)


# ───────────────────────── phases
def ph_init(a):
    cfg = C.build_config(a.profile, a.project, a.dataset, a.vcmrs_archive, json.loads(a.override) if a.override else None)
    target = L.CONFIG_FILE
    new = json.dumps(cfg, indent=2, ensure_ascii=False, sort_keys=True)
    if target.exists():
        old = json.dumps(json.loads(target.read_text(encoding="utf-8")), indent=2, ensure_ascii=False, sort_keys=True)
        if old == new:
            print("configuration déjà présente et identique :", target); return 0
        raise SystemExit(f"{target} existe avec un contenu DIFFÉRENT. Une configuration gelée n'est jamais écrasée : choisir un autre ECOVCM8_CONFIG "
                         "ou un autre dossier de projet (--project).")
    Path(cfg["PROJECT_DIR"]).mkdir(parents=True, exist_ok=True); target.parent.mkdir(parents=True, exist_ok=True); target.write_text(new, encoding="utf-8")
    print("configuration écrite :", target, "| profil", cfg["PROFILE"], "| empreinte protocole", L.exp_hash(cfg))
    return 0

def ph_cost(a):
    import ecovcm8_cost as K
    cfg = L.load_cfg(); est = K.estimate(cfg); print(K.render(est))
    (L.paths(cfg).results / f"cost_estimate_{cfg['PROFILE']}.json").write_text(json.dumps(est, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0

def ph_ccheck_cost(a):
    import ecovcm8_cost as K
    cfg = L.load_cfg(); est = K.estimate_ccheck(cfg, window_s=a.window_s, reps=a.reps); print(K.render_ccheck(est))
    (L.paths(cfg).results / "cost_estimate_ccheck.json").write_text(json.dumps(est, indent=2, ensure_ascii=False), encoding="utf-8"); return 0

def ph_prepare(a):
    import pandas as pd
    cfg = L.load_cfg(); P = L.paths(cfg); _log(cfg, "prepare", "start"); ff = _ff(cfg)
    seqs = {s["name"]: s for s in L.list_sequences(cfg["DATASET_ROOT"], cfg["SPLIT"])}
    miss = [n for n in cfg["SEQUENCE_NAMES"] if n not in seqs]
    if miss:
        raise RuntimeError(f"séquences absentes du jeu de données : {miss}")
    for n in cfg["SEQUENCE_NAMES"]:
        s = seqs[n]
        if s["ann_file"] is None:
            raise RuntimeError(f"annotation absente pour {n}")
        man = L.prepare_sequence(cfg, s); L.create_source(cfg, ff, n); print(f"{n} : {len(man)} images {int(man.width.iloc[0])}x{int(man.height.iloc[0])}")
    (P.results / "hardware.json").write_text(json.dumps(L.hardware_info(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    _log(cfg, "prepare", "end"); return 0

def ph_idle(a):
    cfg = L.load_cfg(); P = L.paths(cfg); _log(cfg, "idle", "start", {"state": a.state})
    if a.state == "nocuda":
        from ecovcm8_runs import assert_no_cuda; assert_no_cuda("idle nocuda")
    probe = _probe(cfg, "idle"); tr = _tracker(cfg, probe)
    if a.state == "cuda":                                    # état « détecteur chargé » : contexte CUDA créé dans CE processus
        det = L.get_detector(cfg); L.warmup_detector(cfg, det)
    r = tr.measure(a.state, recheck=a.recheck)
    (P.results / "energy_capabilities.json").write_text(json.dumps({"capabilities": probe.capabilities(), "idle_last": r}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: r.get(k) for k in ("state", "gpu_idle_w", "gpu_pstate", "gpu_sm_clock_mean_mhz", "gpu_util_mean_pct", "idle_seconds")}, ensure_ascii=False))
    _log(cfg, "idle", "end", {"state": a.state}); return 0

def _energy_ctx(cfg, tag, state):
    if not cfg["ENERGY"]["enabled"]:
        return None, None
    probe = _probe(cfg, tag); tr = _tracker(cfg, probe); tr.measure(state); return probe, tr

def ph_encode(a):
    _require_ready(L.load_cfg())
    import ecovcm8_runs as R
    cfg = L.load_cfg(); _log(cfg, "encode", "start"); ff = _ff(cfg); sel = _selected(cfg)
    probe, tr = _energy_ctx(cfg, "enc", "nocuda")
    names = set(x.strip() for x in a.codecs.split(",") if x.strip()) if getattr(a, "codecs", None) else None
    if names is not None:
        unknown = names - {e["name"] for e in cfg["CODECS"]}
        if unknown:
            raise SystemExit(f"codecs inconnus de la configuration : {sorted(unknown)} ; connus : {sorted({e['name'] for e in cfg['CODECS']})}")
        print("encodage restreint aux codecs :", sorted(names))
    n = R.encode_baselines(cfg, ff, sel, probe, tr, max_tasks=a.max_tasks, enabled_names=names)
    if tr is not None:
        tr.measure("nocuda", recheck=True)                   # repos de FIN : sert à contrôler la dérive pendant la phase
    _log(cfg, "encode", "end", {"tasks_done": n}); return 0

def ph_decode(a):
    _require_ready(L.load_cfg())
    import ecovcm8_runs as R
    cfg = L.load_cfg(); _log(cfg, "decode", "start"); ff = _ff(cfg)
    probe, tr = _energy_ctx(cfg, "dec", "nocuda")
    n = R.decode_baselines(cfg, ff, probe, tr, max_tasks=a.max_tasks)
    if tr is not None:
        tr.measure("nocuda", recheck=True)
    _log(cfg, "decode", "end", {"tasks_done": n}); return 0

def ph_vcmrs(a):
    _require_ready(L.load_cfg())
    import ecovcm8_runs as R
    cfg = L.load_cfg(); _log(cfg, "vcmrs", "start", {"level": a.level}); ff = _ff(cfg); sel = _selected(cfg)
    if a.sequences:
        want = a.sequences.split(","); bad = [x for x in want if x not in sel]
        if bad:
            raise SystemExit(f"séquences inconnues du profil : {bad}")
        sel = want
    probe, tr = _energy_ctx(cfg, "vcmrs", "nocuda")
    qs = [int(x) for x in a.qualities.split(",")] if a.qualities else cfg["VCMRS"]["QUALITIES"]
    choices = json.loads(Path(a.choices).read_text(encoding="utf-8")) if a.choices else None
    fails = R.run_vcmrs(cfg, ff, a.root, a.python, a.level, qs, sel, choices, probe, tr, timeout=cfg["VCMRS"]["TIMEOUT_S"], allow_resize=cfg["VCMRS"]["ALLOW_RESIZE"], stop_on_error=not a.continue_on_error)
    if tr is not None:
        tr.measure("nocuda", recheck=True)
    _log(cfg, "vcmrs", "end", {"level": a.level, "failures": len(fails)}); return 1 if fails else 0

def ph_vcmrs_repeat(a):
    _require_ready(L.load_cfg())
    import ecovcm8_runs as R
    cfg = L.load_cfg(); _log(cfg, "vcmrs-repeat", "start", {"level": a.level}); ff = _ff(cfg); sel = _selected(cfg)[: int(cfg["VCMRS"]["TIMING_SEQS"])]
    probe, tr = _energy_ctx(cfg, "vcmrs_rep", "nocuda"); q = int(a.quality)
    choices = json.loads(Path(a.choices).read_text(encoding="utf-8")) if a.choices else None
    reps = tuple(range(2, int(cfg["VCMRS"]["TIMING_REPEATS"]) + 1))
    for s in sel:
        R.repeat_vcmrs(cfg, ff, a.root, a.python, a.level, q, s, reps, choices, cfg["VCMRS"]["TIMEOUT_S"], probe, tr)
    _log(cfg, "vcmrs-repeat", "end", {"level": a.level}); return 0

def ph_reference(a):
    import ecovcm8_runs as R
    cfg = L.load_cfg(); _log(cfg, "reference", "start"); ff = _ff(cfg); R.run_references(cfg, ff, _selected(cfg)); _log(cfg, "reference", "end"); return 0

def ph_detect(a):
    import ecovcm8_runs as R
    cfg = L.load_cfg(); _log(cfg, "detect", "start"); det = L.get_detector(cfg); L.warmup_detector(cfg, det)
    probe, tr = _energy_ctx(cfg, "det", "cuda")             # repos mesuré APRÈS chargement du détecteur (état « cuda »)
    n = R.detect_all(cfg, probe, tr, max_tasks=a.max_tasks)
    if tr is not None:
        tr.measure("cuda", recheck=True)
    _log(cfg, "detect", "end", {"tasks_done": n}); return 0

def ph_quality(a):
    import ecovcm8_runs as R
    cfg = L.load_cfg(); _log(cfg, "quality", "start"); R.quality_all(cfg); _log(cfg, "quality", "end"); return 0

def ph_consolidate(a):
    import ecovcm8_analysis as A
    cfg = L.load_cfg(); cfg = sub_cfg(cfg, "primary") if has_posthoc(cfg) else cfg      # analyse principale = points confirmatoires seuls
    by_rep, cfg_df = A.consolidate(cfg)
    print(f"runs_by_rep.csv : {len(by_rep)} lignes ; benchmark_v8.csv : {len(cfg_df)} configurations, {cfg_df.sequence.nunique()} séquences, codecs {sorted(cfg_df.codec.unique())}")
    return 0

CORE_CODECS = ("H264", "HEVC", "AV1_SVT")

def has_posthoc(cfg):
    """Vrai si la configuration contient des points AJOUTÉS APRÈS le résultat confirmatoire (cfg['PRIMARY'] = points confirmatoires) ou des presets non standard."""
    return bool(cfg.get("PRIMARY")) or any(e["name"] not in CORE_CODECS for e in cfg["CODECS"])

def sub_cfg(cfg, which):
    """Vues de la configuration (copie) :
    « primary »  = analyse PRINCIPALE : H264, HEVC, AV1_SVT restreints aux valeurs confirmatoires cfg['PRIMARY']['CODECS'] + VCM-RS aux QP cfg['PRIMARY']['VCMRS_QUALITIES'] ;
    « extended » = sensibilité post-hoc : H264, HEVC, AV1_SVT avec TOUTES les valeurs + VCM-RS avec tous les QP (sans presets) ;
    « presets »  = facteur preset : x264 et x265 tous presets, sans AV1 ni VCM-RS."""
    c = json.loads(json.dumps(cfg)); prim = cfg.get("PRIMARY") or {}
    if which in ("primary", "extended"):
        c["CODECS"] = [e for e in c["CODECS"] if e["name"] in CORE_CODECS]
        if which == "primary" and prim:
            for e in c["CODECS"]:
                e["values"] = [v for v in e["values"] if v in prim["CODECS"][e["name"]]]
            c["VCMRS"]["QUALITIES"] = [q for q in c["VCMRS"]["QUALITIES"] if q in prim["VCMRS_QUALITIES"]]
    else:
        c["CODECS"] = [e for e in c["CODECS"] if e["name"].split("-")[0] in ("H264", "HEVC")]
        c["VCMRS"] = dict(c["VCMRS"], LEVELS=[], COMBINED_LEVELS=[])
    return c

def _analyse_vue(cfg, which, out):
    """Consolide et analyse une vue ; écrit les tables dans `out` (sous-dossier de results/). Retourne le nombre de lignes de configuration."""
    import ecovcm8_analysis as A
    P = L.paths(cfg); c = sub_cfg(cfg, which); r, d = A.consolidate(c, write=False)
    if len(d) == 0:
        print(f"vue « {which} » : aucune configuration complète pour l'instant (analyse ignorée)"); return 0
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "benchmark_vue.csv", index=False); r.drop(columns=["cmd", "patches", "bitstream_files"], errors="ignore").to_csv(out / "runs_by_rep_vue.csv", index=False)
    w = A.run_analysis(c, d, r, out_dir=out); print(f"tables écrites (vue « {which} », dossier {out.name}/) :", w); return len(d)

def ph_analyze(a):
    import ecovcm8_analysis as A, pandas as pd
    cfg = L.load_cfg(); P = L.paths(cfg)
    if not has_posthoc(cfg):
        by_rep, cfg_df = A.consolidate(cfg)
        w = A.run_analysis(cfg, cfg_df, by_rep); print("tables écrites :", w); return 0
    # tous les codecs, tous les points : tables brutes (traçabilité)
    allr, alld = A.consolidate(cfg, write=False)
    allr.drop(columns=["cmd", "patches", "bitstream_files"], errors="ignore").to_csv(P.results / "runs_by_rep_all_codecs.csv", index=False); alld.to_csv(P.results / "benchmark_all_codecs.csv", index=False)
    # 1) ANALYSE PRINCIPALE (confirmatoire) : points confirmatoires seulement, dans results/ (même emplacement que T10)
    c1 = sub_cfg(cfg, "primary"); by_rep, cfg_df = A.consolidate(c1)
    w = A.run_analysis(c1, cfg_df, by_rep); print("tables écrites (ANALYSE PRINCIPALE, points confirmatoires) :", w)
    # 2) sensibilité post-hoc : tous les points des encodeurs de référence + VCM-RS
    if cfg.get("PRIMARY"):
        _analyse_vue(cfg, "extended", P.results / "sensibilite_post_hoc")
    # 3) facteur preset
    if any(e["name"] not in CORE_CODECS for e in cfg["CODECS"]):
        _analyse_vue(cfg, "presets", P.results / "presets")
    return 0

def ph_dev_candidates(a):
    """Séquences de DÉVELOPPEMENT possibles : tous les splits autres que celui d'analyse (val) — ex. train, dev/test-dev —, avec annotations. Lecture seule."""
    import pandas as pd
    cfg = L.load_cfg(); analysis = set(C.SEQUENCES_V7)
    all_splits = L.find_visdrone_splits(cfg["DATASET_ROOT"])
    print("splits trouvés :", {d["split"]: sum(1 for p in d["sequences_dir"].iterdir() if p.is_dir()) for d in all_splits})
    if a.split:
        seqs = L.list_sequences(cfg["DATASET_ROOT"], a.split)
    else:
        seqs = [s for s in L.list_sequences(cfg["DATASET_ROOT"], None) if cfg["SPLIT"] not in s["split"]]
    seqs = [s for s in seqs if s["name"] not in analysis and s["ann_file"] is not None]
    if not seqs:
        print(f"⚠ Aucune séquence de développement annotée en dehors du split d'analyse « {cfg['SPLIT']} » (et des {len(analysis)} séquences d'analyse). "
              f"Calibration (profil B) impossible sans toucher aux séquences d'analyse : ajouter un split (train / dev) au Drive, ou décision du groupe : limite à déclarer. "
              f"Pas bloquant pour smoke et A_minimum.")
        return 0
    prof = pd.DataFrame([L.sequence_profile(s, cfg) for s in seqs]); prof = prof[prof.n_frames_window >= cfg["FRAMES_PER_SEQ"]]
    print(f"{len(prof)} séquences de développement candidates (splits : {sorted(prof.split.unique())}) ; extrait :")
    print(prof.sort_values("boxes_per_frame")[["split", "name", "n_frames_total", "width", "height", "boxes_per_frame", "median_box_px"]].head(a.n * 3).to_string(index=False))
    prof.to_csv(L.paths(cfg).results / "dev_candidates.csv", index=False); return 0

def _thin(vals, k):
    """Garde au plus k valeurs réparties régulièrement, extrémités conservées."""
    vals = sorted(vals)
    if len(vals) <= k: return vals
    idx = sorted({round(i * (len(vals) - 1) / (k - 1)) for i in range(k)}); return [vals[i] for i in idx]

def ph_calibrate_propose(a):
    """Applique la règle de calibration écrite avant calcul (PREREGISTRATION §4) au calibration_report.csv des séquences de développement. NE VALIDE RIEN.
    La règle écrite dit « la plus petite valeur de CRF dont la rétention médiane atteint ≥ 0,95 » : prise à la lettre, c'est presque toujours la plus petite valeur testée.
    L'interprétation alternative probable (« la plus GRANDE valeur qui atteint encore 0,95 ») est calculée à côté ; le groupe choisit, et le choix est tracé."""
    import pandas as pd
    cfg = L.load_cfg(); P = L.paths(cfg); t = pd.read_csv(P.results / "calibration_report.csv"); maxv = {"H264": 51, "HEVC": 51, "AV1_SVT": 63}; kmax = {"H264": 8, "HEVC": 8, "AV1_SVT": 6}
    out = {"regle": "docs/PREREGISTRATION_V8.md §4", "sequences_dev": cfg.get("SEQUENCE_NAMES"), "split_dev": cfg.get("SPLIT"), "variantes": {}, "table": t.round(4).to_dict("records")}
    for variant in ("litterale", "alternative"):
        grid = {}
        for codec, g in t.groupby("codec"):
            if codec not in maxv: continue
            g = g.sort_values("value"); ok = g[g.ap_retention >= 0.95]
            lo = float((ok.value.min() if variant == "litterale" else ok.value.max()) if len(ok) else g.value.min())
            vals = [int(v) for v in g.value if lo <= v <= maxv[codec]]
            if maxv[codec] not in vals and maxv[codec] in set(g.value.astype(int)): vals.append(maxv[codec])
            grid[codec] = _thin(vals, kmax[codec])
        out["variantes"][variant] = {"h264": grid.get("H264", []), "hevc": grid.get("HEVC", []), "av1": grid.get("AV1_SVT", []),
                                     "vcmrs_qualities": [30, 35, 40, 45], "note_vcmrs": "NON calibré ici (VCM-RS non exécuté sur les séquences de développement) : QP candidats conservés a priori"}
    (P.results / "calibration_proposal.json").write_text(json.dumps(out, indent=2, ensure_ascii=False)); print(json.dumps(out["variantes"], indent=1)); return 0

def _tab(df):
    try: return df.to_markdown(index=False)
    except ImportError: return "```\n" + df.to_string(index=False) + "\n```"

def ph_summary(a):
    """Synthèse lisible (et registre des nombres) générée UNIQUEMENT à partir des CSV/JSON de results/ ; chaque ligne cite son fichier source."""
    import pandas as pd
    cfg = L.load_cfg(); R = L.paths(cfg).results; md = [f"# Synthèse automatique — profil {cfg['PROFILE']} — empreinte protocole {L.exp_hash(cfg)}\n",
        "Tout nombre ci-dessous est lu dans le fichier indiqué. Statuts : MESURÉ / MODÉLISÉ / ESTIMÉ comme dans la pré-inscription.\n"]
    def sec(title, f, df=None, cols=None, n=60):
        fp = R / f
        if df is None:
            if not fp.exists(): md.append(f"## {title}\n_fichier absent : {f}_\n"); return
            df = pd.read_csv(fp)
        if cols: df = df[[c for c in cols if c in df]]
        md.append(f"## {title}\n_source : `results/{f}`_\n\n" + _tab(df.head(n).round(4)) + "\n")
    sec("Contrôle B1 (puissance GPU nette des encodeurs CPU)", "b1_check.csv"); sec("Qualité des fenêtres de mesure", "window_quality.csv"); sec("Déterminisme des flux", "determinism.csv")
    sec("Différences appariées (iso-débit, bootstrap sur séquences)", "pairwise_summary.csv"); sec("Iso-précision : statuts", "iso_precision_status.csv"); sec("BD-rate (valides et non valides)", "bd_rate.csv")
    sec("Inversions de gagnant", "winner_flips_summary.csv")
    fp = R / "decision_H.json"
    if fp.exists():
        d = json.loads(fp.read_text()); md.append("## Décision sur H (règle écrite avant calcul)\n_source : `results/decision_H.json`_\n")
        for k, v in d["par_definition"].items(): md.append(f"- **{k}** : {v['verdict_H']} (séquences : {v['n_sequences']}, cellules : {v['n_cellules']})")
        md.append(f"\n> {d['avertissement']}\n")
    sec("Pareto (fréquence de non-dominance)", "pareto_ap_rate_energy.csv"); 
    fp = R / "benchmark_v8.csv"
    if fp.exists():
        b = pd.read_csv(fp); g = b.groupby("codec").agg(n=("run_id", "count"), debit_median_kbps=("bitrate_kbps", "median"), ap50_median=("ap50_gt", "median"), retention_mediane=("ap_retention", "median"),
                                                       temps_codec_ms_img=("time_codec_ms_img", "median"), e_codec_j_img=("e_codec_j_img", "median")).reset_index()
        sec("Médianes par encodeur (descriptif : grilles différentes, PAS une comparaison à débit égal)", "benchmark_v8.csv", df=g)
    (R / "synthese_resultats.md").write_text("\n".join(md), encoding="utf-8"); print("écrit :", R / "synthese_resultats.md"); return 0

def ph_calibrate_report(a):
    """Après un passage du profil calibration_dev : table valeur → débit → rétention d'AP par codec (moyenne sur les séquences de développement) et plages
    communes. NE CHOISIT RIEN : la grille retenue est décidée par le groupe et écrite dans results/calibration_decision.json (validated_by_group)."""
    import pandas as pd, ecovcm8_analysis as A
    cfg = L.load_cfg(); P = L.paths(cfg); by_rep, d = A.consolidate(cfg, write=False)
    t = d.groupby(["codec", "value"]).agg(bitrate_kbps=("bitrate_kbps", "median"), ap_retention=("ap_retention", "median"), n_seq=("sequence", "nunique")).reset_index()
    t.to_csv(P.results / "calibration_report.csv", index=False); print(t.round(3).to_string(index=False))
    rng = t.groupby("codec").bitrate_kbps.agg(["min", "max"]); print("\nplage de débit par codec :\n", rng.round(1).to_string())
    print("\nplage commune à tous les codecs :", round(rng["min"].max(), 1), "–", round(rng["max"].min(), 1), "kb/s")
    return 0

def ph_content(a):
    import ecovcm8_content as CT
    cfg = L.load_cfg(); T = CT.content_table(cfg); print(T.round(3).to_string()); return 0

def ph_provenance(a):
    import ecovcm8_provenance as PV
    cfg = L.load_cfg(); m, c = PV.write_all(cfg, a.vcmrs_root); print("manifeste écrit ; empreintes :", len(c), "fichiers"); return 0

def ph_validate(a):
    import ecovcm8_validation as V, ecovcm8_analysis as A, pandas as pd
    cfg = L.load_cfg(); P = L.paths(cfg); by_rep, d = A.consolidate(cfg, write=False)
    t = V.protocol_checks(cfg, d.merge(by_rep.groupby("run_id").agg(enc_cuda_ctx_in_main=("cuda_ctx_in_main", "max")).reset_index(), on="run_id", how="left"))
    t.to_csv(P.results / "validation_protocol.csv", index=False); print(t.to_string(index=False))
    if a.pycoco_sequence:
        r = V.ap50_vs_pycocotools(cfg, a.pycoco_sequence); (P.results / "validation_ap50_pycocotools.json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
        print("AP50 maison vs pycocotools :", r["ap50_maison"], r["ap50_coco_moyenne_classes"], "| écart moyen par classe", round(r["ecart_abs_moyen_par_classe"], 4), "|", r["verdict"])
    if a.v7_csv:
        x = V.v7_crosscheck(d, a.v7_csv); x.to_csv(P.results / "validation_v7_crosscheck.csv", index=False); print(x.round(4).to_string(index=False))
    return 0

def ph_figures(a):
    import ecovcm8_analysis as A, ecovcm8_figures as F
    cfg0 = L.load_cfg(); cfg = sub_cfg(cfg0, "primary") if has_posthoc(cfg0) else cfg0      # F1–F8 : analyse principale (points confirmatoires)
    by_rep, d = A.consolidate(cfg, write=False); print("figures :", F.make_all(cfg, d))
    if has_posthoc(cfg0):
        try:
            if cfg0.get("PRIMARY"):
                F.fig_posthoc(cfg0, A.consolidate(sub_cfg(cfg0, "extended"), write=False)[1])
            if any(e["name"] not in CORE_CODECS for e in cfg0["CODECS"]):
                F.fig_presets(cfg0, A.consolidate(sub_cfg(cfg0, "presets"), write=False)[1])
        except Exception as e:
            print("figures post-hoc / presets non produites :", repr(e)[:200])
    return 0

def ph_status(a):
    import ecovcm8_runs as R, ecovcm8_cost as K
    cfg = L.load_cfg(); P = L.paths(cfg); h = L.exp_hash(cfg); sel = cfg["SEQUENCE_NAMES"]
    plan = R.plan_baseline_tasks(cfg, sel); keys = {t["key"] for t in plan}
    def n(f, field="key"):
        return len({r[field] for r in L.read_jsonl(P.results / f) if r.get("exp_hash") == h and r.get(field) in keys})
    print(f"profil {cfg['PROFILE']} | empreinte {h} | blocages campagne : {C.check_ready_for_campaign(cfg, cfg['PROJECT_DIR']) or 'aucun'}")
    print(f"baselines : encodage {n('stage_encode.jsonl')}/{len(plan)} | décodage {n('stage_decode.jsonl')}/{len(plan)}")
    print("erreurs journalisées :", len(L.read_jsonl(P.results / "stage_errors.jsonl")))
    return 0

def ph_d2(a):
    """Test D2 (≈ 4 min, À AUTORISER AVANT) : un encodage x264 CPU mesuré (1) sans contexte CUDA, (2) après création d'un contexte CUDA vide dans le même
    processus. Isole l'effet « contexte CUDA » sur la puissance GPU nette (hypothèse H1 de B1). Écrit results/d2_context_test.json ; ne modifie rien d'autre."""
    import ecovcm8_runs as R, ecovcm8_energy as EN
    cfg = L.load_cfg(); P = L.paths(cfg); ff = _ff(cfg); sel = _selected(cfg)[:1]; name = sel[0]
    probe = _probe(cfg, "d2"); tr = _tracker(cfg, probe); src, _ = L.create_source(cfg, ff, name)
    codec = next(c for c in cfg["CODECS"] if c["encoder"] == "libx264"); v = codec["values"][len(codec["values"]) // 2]
    out = P.work / "_d2.h264"; res = {"sequence": name, "codec": codec["name"], "value": v, "windows": []}
    R.assert_no_cuda("d2 étape 1")
    cmd = L.build_encode_cmd(cfg, ff, codec, v, src, out)
    for state in ("nocuda", "cuda"):
        if state == "cuda":
            import torch; torch.zeros(1, device="cuda"); torch.cuda.synchronize()          # crée le contexte CUDA, sans charger de modèle
        idle = tr.measure(state)
        for rep in range(3):
            r, _ = R._measure_cmd(cfg, probe, tr, name, cmd, f"d2|{state}|{rep}", state=state, min_window_s=cfg["ENERGY"]["min_window_s_codec"])
            if r is None:
                raise RuntimeError("d2 : l'encodage de test a échoué (voir la commande et FFmpeg)")
            res["windows"].append({"state": state, "rep": rep, "idle_w": idle.get("gpu_idle_w"), "idle_pstate": idle.get("gpu_pstate"), "k": r["k_replays"], "wall_s": r["op_wall_s"],
                                   "gpu_net_j": r.get("m_gpu_net_j"), "gpu_net_w": (r["m_gpu_net_j"] / r["op_wall_s"]) if r.get("m_gpu_net_j") is not None else None,
                                   "gpu_mean_w": r.get("gpu_mean_w"), "gpu_util_mean_pct": r.get("gpu_util_mean_pct"), "pstate_end": r.get("gpu_pstate_end"), "sm_mhz": r.get("gpu_sm_clock_mean_mhz")})
    thr = cfg["ENERGY"]["b1_acceptance_net_gpu_w"]
    by = {s: [w["gpu_net_w"] for w in res["windows"] if w["state"] == s and w["gpu_net_w"] is not None] for s in ("nocuda", "cuda")}
    res["median_net_w"] = {s: (sorted(v_)[len(v_) // 2] if v_ else None) for s, v_ in by.items()}
    res["criterion"] = f"net GPU < {thr} W pour un encodeur CPU (écrit avant calcul)"
    res["verdict"] = {s: ("sous le seuil" if (m is not None and m < thr) else "au-dessus du seuil") for s, m in res["median_net_w"].items()}
    (P.results / "d2_context_test.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"); out.unlink(missing_ok=True)
    print(json.dumps({k: res[k] for k in ("median_net_w", "verdict")}, ensure_ascii=False)); return 0


def _cc_probe(cfg, P, cc_w):
    """Sonde d'énergie avec CodeCarbon (puissance CPU imposée). Fonction séparée pour pouvoir la remplacer dans les tests sans GPU."""
    import ecovcm8_energy as EN
    en = cfg["ENERGY"]
    return EN.EnergyProbe(sample_interval=en["sample_interval"], cpu_w_per_core=en["cpu_w_per_core"], use_codecarbon=True, codecarbon_cpu_w=cc_w, codecarbon_interval=1.0,
                          samples_path=P.results / "raw_energy_samples_ccheck.jsonl")

def ph_ccheck(a):
    """V10 — CONTRÔLE CROISÉ « CodeCarbon corrigé » (≈ 6 min, À AUTORISER AVANT ; voir docs/AMENDEMENT_V10_CODECARBON.md, critères écrits avant calcul).
    Mesure, dans les MÊMES fenêtres, (a) notre énergie (GPU net NVML par état + CPU modélisé secondes-CPU × W/cœur) et (b) CodeCarbon configuré ainsi :
    repos par état (GPU), fenêtres longues (>= window_s, défaut 20 s), puissance CPU IMPOSÉE = W/cœur × THREADS (CPU = puissance imposée × durée).
    Trois encodeurs CPU (H.264, HEVC, AV1) sur la 1re séquence, point médian de grille, `reps` répétitions. Aucun résultat principal n'est modifié :
    écrit results/codecarbon_check.csv et .json. Le CPU reste ESTIMÉ dans les deux cas ; ce contrôle ne le transforme pas en mesure."""
    import ecovcm8_runs as R, ecovcm8_energy as EN
    cfg = L.load_cfg(); P = L.paths(cfg); ff = _ff(cfg); name = _selected(cfg)[0]; en = cfg["ENERGY"]
    if not en.get("enabled"):
        raise SystemExit("ccheck : l'énergie est désactivée dans cette configuration")
    R.assert_no_cuda("ccheck")
    threads = int(cfg["THREADS"]); cc_w = float(en["cpu_w_per_core"]) * threads; win = float(a.window_s); reps = int(a.reps)
    probe = _cc_probe(cfg, P, cc_w)
    out_json = P.results / "codecarbon_check.json"
    if probe.cc is None or not probe.cc.ok:
        err = getattr(probe.cc, "err", "CodeCarbon non importé")
        out_json.write_text(json.dumps({"verdict": "CODECARBON INDISPONIBLE", "erreur": err, "aide": "pip install codecarbon (cellule dédiée du notebook), puis relancer"}, indent=2, ensure_ascii=False), encoding="utf-8")
        print("⛔ CodeCarbon indisponible :", err); return 2
    _log(cfg, "ccheck", "start", {"window_s": win, "reps": reps, "cc_cpu_power_w": cc_w})
    tr = _tracker(cfg, probe); tr.measure("nocuda"); src, _ = L.create_source(cfg, ff, name); rows = []
    for cname in ("H264", "HEVC", "AV1_SVT"):
        codec = next(c for c in cfg["CODECS"] if c["name"] == cname); v = codec["values"][len(codec["values"]) // 2]
        out = P.work / f"_ccheck.{cname}"; cmd = L.build_encode_cmd(cfg, ff, codec, v, src, out)
        for rep in range(reps):
            r, _ = R._measure_cmd(cfg, probe, tr, name, cmd, f"ccheck|{cname}|{rep}", state="nocuda", min_window_s=win)
            if r is None:
                raise RuntimeError(f"ccheck : encodage de test {cname} échoué")
            rows.append({"sequence": name, "codec": cname, "value": v, "rep": rep, "threads": threads, "k_replays": r["k_replays"], "window_wall_s": r["window_wall_s"], "op_wall_s": r["op_wall_s"],
                         "op_cpu_s": r["op_cpu_s"], "ours_cpu_model_j": r.get("m_cpu_model_j"), "ours_gpu_net_j": r.get("m_gpu_net_j"), "cc_cpu_j": r.get("cc_cpu_j"), "cc_gpu_j": r.get("cc_gpu_j"),
                         "cc_gpu_net_j": r.get("cc_gpu_net_j"), "cc_ram_j": r.get("cc_ram_j"), "cc_status": r.get("cc_status"), "idle_gpu_w": r.get("idle_gpu_w"), "window_ge_min": r.get("window_ge_min")})
        out.unlink(missing_ok=True)
    tr.measure("nocuda", recheck=True)
    import pandas as pd, numpy as np
    d = pd.DataFrame(rows)
    d["cpu_utilisation"] = d.op_cpu_s / (d.op_wall_s * d.threads)
    d["ratio_cc_cpu_over_ours"] = d.cc_cpu_j / d.ours_cpu_model_j
    d["gpu_net_diff_w"] = (d.cc_gpu_net_j - d.ours_gpu_net_j) / d.op_wall_s
    d.to_csv(P.results / "codecarbon_check.csv", index=False)
    crit = {"C1_gpu_net_agreement": "|P_gpu_net(CodeCarbon) − P_gpu_net(nous)| <= 1,0 W dans toutes les fenêtres (les deux lisent NVML ; contrôle d'implémentation)",
            "C2_windows": f"100 % des fenêtres >= 0,9 × {win:g} s", "C3_cc_cpu_nonzero": "énergie CPU CodeCarbon > 0 dans 100 % des fenêtres (défaut de V7 : zéro en mode cpu_load)",
            "C4_info_only": "ratio énergie CPU CodeCarbon / énergie CPU modélisée par codec = information (≈ taux d'occupation des cœurs), sans seuil"}
    ok1 = bool((d.gpu_net_diff_w.abs() <= 1.0).all()); ok2 = bool(d.window_ge_min.fillna(False).all()); ok3 = bool((d.cc_cpu_j.fillna(0) > 0).all())
    per = d.groupby("codec").agg(ratio_cc_cpu_over_ours=("ratio_cc_cpu_over_ours", "median"), cpu_utilisation=("cpu_utilisation", "median"), cc_ram_j_median=("cc_ram_j", "median"),
                                 max_abs_gpu_net_diff_w=("gpu_net_diff_w", lambda x: float(np.max(np.abs(x))))).reset_index()
    res = {"statut": "ESTIMÉ (CPU imposé × durée ; GPU = NVML net du repos de l'état) — secondaire, non utilisé pour conclure", "sequence": name, "threads": threads, "cc_cpu_power_imposed_w": cc_w,
           "window_s_requested": win, "reps": reps, "codecarbon": probe.cc.info, "criteres_ecrits_avant_calcul": crit,
           "verdicts": {"C1": ok1, "C2": ok2, "C3": ok3}, "par_codec": per.round(4).to_dict(orient="records"),
           "lecture": ("Avec une puissance CPU imposée, CodeCarbon donne P_imposée × durée ; notre modèle donne W/cœur × secondes-CPU. Le rapport reflète donc surtout le taux d'occupation "
                       "des cœurs. Ce contrôle ne rend PAS l'énergie CPU mesurée : RAPL reste illisible sous Colab.")}
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({"verdicts": res["verdicts"], "par_codec": res["par_codec"]}, ensure_ascii=False, default=str)); _log(cfg, "ccheck", "end", res["verdicts"]); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = ap.add_subparsers(dest="phase", required=True)
    p = sp.add_parser("init"); p.add_argument("profile"); p.add_argument("--project", required=True); p.add_argument("--dataset", required=True); p.add_argument("--vcmrs-archive"); p.add_argument("--override"); p.set_defaults(f=ph_init)
    for nm, f in (("cost", ph_cost), ("prepare", ph_prepare), ("reference", ph_reference), ("quality", ph_quality), ("consolidate", ph_consolidate), ("status", ph_status), ("d2", ph_d2)):
        sp.add_parser(nm).set_defaults(f=f)
    p = sp.add_parser("idle"); p.add_argument("state", choices=["nocuda", "cuda"]); p.add_argument("--recheck", action="store_true"); p.set_defaults(f=ph_idle)
    for nm, f in (("encode", ph_encode), ("decode", ph_decode), ("detect", ph_detect)):
        p = sp.add_parser(nm); p.add_argument("--max-tasks", type=int)
        if nm == "encode":
            p.add_argument("--codecs", help="noms de codecs séparés par des virgules (ex. H264,HEVC,AV1_SVT) : n'encoder que ceux-là")
        p.set_defaults(f=f)
    p = sp.add_parser("vcmrs"); p.add_argument("--root", required=True); p.add_argument("--python", required=True); p.add_argument("--level", required=True); p.add_argument("--qualities")
    p.add_argument("--choices"); p.add_argument("--sequences", help="liste séparée par des virgules (sous-ensemble du profil)"); p.add_argument("--continue-on-error", action="store_true"); p.set_defaults(f=ph_vcmrs)
    p = sp.add_parser("vcmrs-repeat"); p.add_argument("--root", required=True); p.add_argument("--python", required=True); p.add_argument("--level", required=True); p.add_argument("--quality", required=True)
    p.add_argument("--choices"); p.set_defaults(f=ph_vcmrs_repeat)
    sp.add_parser("analyze").set_defaults(f=ph_analyze); sp.add_parser("figures").set_defaults(f=ph_figures); sp.add_parser("content").set_defaults(f=ph_content)
    p = sp.add_parser("provenance"); p.add_argument("--vcmrs-root"); p.set_defaults(f=ph_provenance)
    p = sp.add_parser("validate"); p.add_argument("--pycoco-sequence"); p.add_argument("--v7-csv"); p.set_defaults(f=ph_validate)
    p = sp.add_parser("calibrate-propose"); p.set_defaults(f=ph_calibrate_propose)
    p = sp.add_parser("ccheck-cost"); p.add_argument("--reps", type=int, default=3); p.add_argument("--window-s", type=float, default=20.0); p.set_defaults(f=ph_ccheck_cost)
    p = sp.add_parser("ccheck"); p.add_argument("--reps", type=int, default=3); p.add_argument("--window-s", type=float, default=20.0); p.set_defaults(f=ph_ccheck)
    p = sp.add_parser("summary"); p.set_defaults(f=ph_summary)
    p = sp.add_parser("dev-candidates"); p.add_argument("--n", type=int, default=5); p.add_argument("--split", default=None, help="nom exact du dossier de split de développement (sinon : tous sauf val)"); p.set_defaults(f=ph_dev_candidates)
    sp.add_parser("calibrate-report").set_defaults(f=ph_calibrate_report)
    a = ap.parse_args(argv)
    try:
        return a.f(a)
    except SystemExit:
        raise
    except Exception:
        try:
            cfg = L.load_cfg(); _log(cfg, a.phase, "error", {"trace": traceback.format_exc()[-1500:]})
        except Exception:
            pass
        traceback.print_exc(); return 2

if __name__ == "__main__":
    sys.exit(main())
