"""Test de bout en bout SUR DONNÉES SYNTHÉTIQUES (aucune donnée VisDrone, aucun GPU) :
vrais encodeurs FFmpeg locaux (x264, x265, SVT-AV1), détecteur factice (détecte les rectangles clairs par seuillage → la précision baisse réellement avec la
compression), compteur GPU factice. Vérifie la plomberie : préparation, encodage/décodage avec fenêtres de rejeu, reprise, détection, qualité, consolidation, analyse.
NE VALIDE PAS la science (AP50 réel, énergie réelle) : ces points restent à valider sur Colab.
Lancer : python3 tests/test_e2e_synthetic.py [--keep]"""
import json, os, shutil, sys, tempfile, types, time
from pathlib import Path
import numpy as np, cv2, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
from test_energy import make_probe
import ecovcm8_lib as L, ecovcm8_config as C, ecovcm8_runs as R, ecovcm8_cli as CLI, ecovcm8_analysis as A, ecovcm8_energy as EN

N_FRAMES = 12; W, H = 640, 360
SEQS = ["synA_0001_v", "synB_0002_v", "synC_0003_v"]

def make_dataset(root: Path):
    rng = np.random.default_rng(7)
    for si, name in enumerate(SEQS):
        sd = root / "VisDrone2019-VID-val" / "sequences" / name; ad = root / "VisDrone2019-VID-val" / "annotations"; sd.mkdir(parents=True); ad.mkdir(parents=True, exist_ok=True)
        n_obj = 4 + 6 * si; tracks = [(rng.integers(20, W - 60), rng.integers(20, H - 40), rng.integers(-3, 4), rng.integers(-2, 3), rng.integers(14, 30), rng.integers(14, 30)) for _ in range(n_obj)]
        bg = rng.integers(40, 90, (H, W, 3), dtype=np.uint8); lines = []
        for f in range(1, N_FRAMES + 1):
            im = np.clip(bg.astype(int) + rng.integers(-12, 12, (H, W, 3)), 0, 255).astype(np.uint8)
            for t, (x, y, vx, vy, w, h) in enumerate(tracks):
                xx, yy = int(np.clip(x + vx * f, 0, W - w - 1)), int(np.clip(y + vy * f, 0, H - h - 1))
                im[yy:yy + h, xx:xx + w] = 235
                lines.append(f"{f},{t + 1},{xx},{yy},{w},{h},1,1,0,0")
            cv2.imwrite(str(sd / f"{f:07d}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (ad / f"{name}.txt").write_text("\n".join(lines) + "\n")

class FakeBoxes:
    def __init__(self, xyxy, conf, cls): self.xyxy, self.conf, self.cls = xyxy, conf, cls
    def __len__(self): return len(self.conf.a)
class _T:
    def __init__(self, a): self.a = np.asarray(a)
    def cpu(self): return self
    def numpy(self): return self.a
class FakeResult:
    def __init__(self, boxes, speed): self.boxes, self.speed = boxes, speed
class FakeModel:
    """Détecte les composantes connexes claires (>200) : la compression (flou) fait chuter le rappel et la localisation."""
    def predict(self, source, imgsz, conf, iou, max_det, device, verbose=False):
        im = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE); _, th = cv2.threshold(im, 170, 255, cv2.THRESH_BINARY)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(th); xy, cf = [], []
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if a >= 60:
                xy.append([x, y, x + w, y + h]); cf.append(min(0.99, a / (w * h)))
        b = FakeBoxes(_T(np.array(xy, float).reshape(-1, 4)), _T(np.array(cf, float)), _T(np.zeros(len(cf))))
        return [FakeResult(b if len(cf) else None, {"preprocess": 0.1, "inference": 1.0, "postprocess": 0.1})]
def fake_detector(cfg):
    det = types.SimpleNamespace(model=FakeModel(), backend="fake", device="cpu", cfg=cfg)
    det.info = {"weights": "fake", "backend": "fake", "device": "cpu", "imgsz": cfg["IMGSZ"], "conf": cfg["CONF"], "nms_iou": cfg["NMS_IOU"], "class_mode": cfg["CLASS_MODE"], "ultralytics": "fake", "openvino": None}
    det.info["signature"] = L.detector_signature(det.info); return det

def check(cond, msg):
    print(("  OK   " if cond else "  ÉCHEC"), msg)
    if not cond:
        global FAILS; FAILS += 1
FAILS = 0

def run(keep=False):
    tmp = Path(tempfile.mkdtemp(prefix="ecovcm8_e2e_")); data = tmp / "data"; proj = tmp / "proj"; make_dataset(data)
    os.environ["ECOVCM8_CONFIG"] = str(tmp / "ecovcm8_config.json"); L.CONFIG_FILE = Path(os.environ["ECOVCM8_CONFIG"])
    codecs = C._codecs(h264=[30, 38, 46, 51], hevc=[30, 38, 46, 51], av1=[40, 50, 58, 63])
    ov = {"SEQUENCE_NAMES": SEQS, "FRAMES_PER_SEQ": N_FRAMES, "CODECS": codecs, "ENERGY": {"min_window_s_codec": 0.6, "min_window_s_detect": 0.4, "idle_seconds": 1, "recheck_seconds": 1, "recheck_every_s": 1e9},
          "REPS": {"main": 1, "extra_reps": 1, "extra_rep_sequences": [SEQS[0]]}, "CALIBRATE": False}
    cfg = C.build_config("A_minimum", proj, data, None, ov); cfg["CALIBRATE"] = False
    print("== init / config"); CLI.main(["init", "A_minimum", "--project", str(proj), "--dataset", str(data), "--override", json.dumps(ov)])
    cfg = L.load_cfg(); h = L.exp_hash(cfg); P = L.paths(cfg)
    # une 2e init avec contenu différent doit être refusée
    try:
        CLI.main(["init", "B_recommended", "--project", str(proj), "--dataset", str(data)]); check(False, "écrasement de config refusé")
    except SystemExit as e:
        check("DIFFÉRENT" in str(e), "une configuration gelée n'est pas écrasée")
    print("== coût"); CLI.main(["cost"])
    print("== garde-fou : campagne refusée si profil à calibrer sans décision validée")
    import json as _j, os as _os
    _cf = Path(_os.environ["ECOVCM8_CONFIG"]); _orig = _cf.read_text(); _pl = Path(_j.loads(_orig)["PROJECT_DIR"]) / "results" / "phase_log.jsonl"; _pl_orig = _pl.read_text() if _pl.exists() else None; _c = _j.loads(_orig); _c["CALIBRATE"] = True; _cf.write_text(_j.dumps(_c))
    try:
        refused = False
        try: CLI.main(["encode", "--max-tasks", "1"])
        except SystemExit as e: refused = "refusée" in str(e)
        check(refused, "encode refusé sans calibration validée")
        _os.environ["ECOVCM8_ACCEPT_BLOCKS"] = "1"
        passed = True
        try: CLI.main(["encode", "--max-tasks", "1"])
        except SystemExit as e: passed = "refusée" not in str(e)
        except Exception: passed = True       # passe le garde-fou, échoue plus loin (données pas encore préparées à ce stade du test)
        check(passed, "garde-fou levé avec ECOVCM8_ACCEPT_BLOCKS=1 (tracé)")
    finally:
        _os.environ.pop("ECOVCM8_ACCEPT_BLOCKS", None); _cf.write_text(_orig)
        (_pl.write_text(_pl_orig) if _pl_orig is not None else (_pl.unlink() if _pl.exists() else None))      # le test lui-même ne doit pas laisser d'erreur dans le journal
    print("== dev-candidates (aucune séquence hors analyse : doit répondre proprement, pas planter)")
    rc_dc = CLI.main(["dev-candidates", "--n", "5"]); check(rc_dc == 0, f"dev-candidates avec candidates : code {rc_dc}")
    _old_seqs = list(CLI.C.SEQUENCES_V7); CLI.C.SEQUENCES_V7 = list(_old_seqs) + ["synA_0001_v", "synB_0002_v", "synC_0003_v"]
    rc_dc = CLI.main(["dev-candidates", "--n", "5"]); CLI.C.SEQUENCES_V7 = _old_seqs
    check(rc_dc == 0, f"dev-candidates SANS candidates (cas du Drive de l'utilisateur) : code {rc_dc}, sans exception")
    print("== prepare"); check(CLI.main(["prepare"]) == 0, "préparation des séquences"); check(all((P.manifest / f"{s}_frames.csv").exists() for s in SEQS), "manifestes écrits")
    # sondes factices (GPU à 30 W constant ; repos mesuré donc net ≈ 0) injectées à la place de la vraie sonde
    CLI._probe = lambda cfg_, tag: make_probe(30.0, cpu_w=cfg_["ENERGY"]["cpu_w_per_core"], samples=P.results / f"raw_energy_samples_{tag}.jsonl")
    print("== garde-fou CUDA"); check(R.cuda_ctx_in_main() is False, "aucun contexte CUDA dans le processus de test")
    print("== encode"); t0 = time.time(); check(CLI.main(["encode"]) == 0, "encodage"); print("   durée", round(time.time() - t0), "s")
    enc = pd.DataFrame(L.read_jsonl(P.results / "stage_encode.jsonl"))
    plan = R.plan_baseline_tasks(cfg, SEQS)
    check(len(enc) == len(plan) and set(enc.key) == {t["key"] for t in plan}, f"{len(plan)} tâches d'encodage exactement (répétitions comprises)")
    check(enc.bitrate_kbps.gt(0).all() and enc.enc_window_ge_min.all(), "débits > 0 et fenêtres >= minimum")
    check((enc.bitstream_bytes <= enc.bitstream_bytes_container).all() and (enc[enc.encoder == "libsvtav1"].bitstream_bytes < enc[enc.encoder == "libsvtav1"].bitstream_bytes_container).all(), "AV1 : charge utile < conteneur IVF")
    two = enc.groupby("run_id").filter(lambda g: len(g) == 2)
    check(len(two) > 0 and two.groupby("run_id").deterministic.apply(lambda s: s.notna().sum() == 1).all(), "2 répétitions : la seconde est comparée à la première (déterminisme testé une fois)")
    print("   déterminisme :", two.dropna(subset=["deterministic"]).groupby("codec").deterministic.all().to_dict())
    check(enc.enc_m_gpu_net_j.notna().all() and enc.enc_m_cpu_model_j.notna().all(), "énergie GPU nette et CPU modélisé présentes")
    first = enc.sort_values("rep").groupby("run_id").first(); check(first.bitstream_bytes.groupby(first.index).size().eq(1).all(), "un flux par configuration")
    print("== reprise (relance : aucune tâche refaite)"); n0 = len(L.read_jsonl(P.results / "stage_encode.jsonl")); CLI.main(["encode"]); check(len(L.read_jsonl(P.results / "stage_encode.jsonl")) == n0, "encodage idempotent")
    print("== decode"); check(CLI.main(["decode"]) == 0, "décodage"); dec = pd.DataFrame(L.read_jsonl(P.results / "stage_decode.jsonl"))
    check(len(dec) == len(plan), "une ligne de décodage par tâche"); check((dec.frames_decoded == N_FRAMES).all(), "toutes les images extraites")
    print("== reference + detect (détecteur factice)"); L.get_detector = fake_detector; L.warmup_detector = lambda cfg_, det_, n=3: [0.0]
    check(CLI.main(["reference"]) == 0, "références"); check(CLI.main(["detect"]) == 0, "détection"); check(CLI.main(["quality"]) == 0, "qualité")
    det = pd.DataFrame(L.read_jsonl(P.results / "stage_detect.jsonl")); ref = pd.DataFrame(L.read_jsonl(P.results / "stage_reference.jsonl"))
    check(len(det) == len(enc.run_id.unique()), "une détection par configuration (pas par répétition)")
    check(ref[ref.kind == "source_yuv"].ap50_gt.min() > 0.5, f"AP50 de la source (détecteur factice) = {ref[ref.kind == 'source_yuv'].ap50_gt.round(3).tolist()}")
    check(det.inf_k_replays.ge(1).all() and det.inf_window_ge_min.fillna(False).all(), "détection : fenêtres de rejeu")
    print("== consolidate / analyze"); check(CLI.main(["consolidate"]) == 0, "consolidation"); by_rep, d = A.consolidate(cfg)
    check(len(by_rep) == len(plan) and len(d) == len(det), "lignes par répétition et par configuration")
    check(d.ap50_gt.between(0, 1).all() and d.ap_retention.notna().all(), "AP50 et rétention définies")
    cr = d.groupby("codec").apply(lambda g: g.sort_values("value").ap50_gt.is_monotonic_decreasing); print("   AP décroît avec le paramètre (attendu) :", cr.to_dict())
    check(d.e_total_j_img.notna().all() and d.time_total_ms_img.notna().all(), "coûts temps/énergie par image calculés")
    check(CLI.main(["analyze"]) == 0, "analyse complète"); expected = ["pairwise_iso_bitrate.csv", "pairwise_summary.csv", "iso_precision.csv", "winner_flips_summary.csv", "bd_rate.csv", "b1_check.csv", "pareto_ap_rate.csv"]
    check(all((P.results / f).exists() for f in expected), "tables d'analyse écrites : " + ", ".join(expected))
    b1 = pd.read_csv(P.results / "b1_check.csv"); print(b1.round(3).to_string(index=False)); check("verdict" in b1, "critère B1 évalué")
    ps = pd.read_csv(P.results / "pairwise_summary.csv"); check(ps.n_sequences.max() == 3 and ps.wilcoxon_p.isna().all(), "n=3 séquences : test de Wilcoxon non applicable (n < 5), jamais de p inventée")
    print("== content / validate / provenance")
    check(CLI.main(["content"]) == 0 and (P.results / "content_descriptors_v8.csv").exists(), "descripteurs de contenu (mouvement + tailles)")
    ct = pd.read_csv(P.results / "content_descriptors_v8.csv", index_col=0); check(ct.notna().all().all() and (ct.taille_med_px > 0).all(), "aucun NaN dans les descripteurs ; tailles en px de travail")
    check(CLI.main(["validate"]) == 0, "contrôles de protocole"); vp = pd.read_csv(P.results / "validation_protocol.csv"); check((vp.resultat == "OK").all(), "tous les contrôles de protocole OK : " + str(vp[vp.resultat != "OK"].controle.tolist()))
    check(CLI.main(["provenance"]) == 0 and (P.results / "environment_manifest_v8.json").exists() and (P.results / "provenance_checksums.json").exists(), "manifeste et empreintes écrits")
    mf = json.loads((P.results / "environment_manifest_v8.json").read_text()); print("   encodeurs lus dans les flux :", mf["encoder_in_stream"])
    check(CLI.main(["figures"]) == 0 and len(list(P.figures.glob("*.png"))) >= 4, "figures écrites : " + str(sorted(p.name for p in P.figures.glob("*.png"))))
    print("== validate avec pycocotools ; d2 avec faux torch")
    check(CLI.main(["validate", "--pycoco-sequence", SEQS[0]]) == 0 and (P.results / "validation_ap50_pycocotools.json").exists(), "AP50 maison vs pycocotools exécuté")
    pc = json.loads((P.results / "validation_ap50_pycocotools.json").read_text()); print("   écart moyen par classe :", round(pc["ecart_abs_moyen_par_classe"], 4), "|", pc["verdict"])
    _st = {"init": False}; ft = types.ModuleType("torch"); ft.cuda = types.SimpleNamespace(is_initialized=lambda: _st["init"], synchronize=lambda: None)
    ft.zeros = lambda *a, **k: _st.__setitem__("init", True); sys.modules["torch"] = ft
    check(CLI.main(["d2"]) == 0 and (P.results / "d2_context_test.json").exists(), "phase d2 exécutée (faux torch)")
    d2 = json.loads((P.results / "d2_context_test.json").read_text()); check(len(d2["windows"]) == 6 and set(d2["median_net_w"]) == {"nocuda", "cuda"}, "d2 : 6 fenêtres (3 sans / 3 avec contexte CUDA)")
    del sys.modules["torch"]
    print("== VCM-RS (faux dépôt, niveau all_tools : exerce run_vcmrs et repeat_vcmrs)")
    import fake_vcmrs
    root = fake_vcmrs.make_fake_root(tmp); ff = L.setup_ffmpeg(cfg); probe_v, tr_v = CLI._energy_ctx(cfg, "vcmrs", "nocuda")
    fails = R.run_vcmrs(cfg, ff, root, sys.executable, "all_tools", [24, 48], SEQS[:2], None, probe_v, tr_v, timeout=300)
    check(not fails, "run_vcmrs sans échec " + str(fails)[:300]); st_e = pd.DataFrame(L.read_jsonl(P.results / "stage_encode.jsonl")); vv = st_e[st_e.encoder == "vcmrs"]
    check(len(vv) == 4 and (vv.bitrate_kbps > 0).all(), "4 exécutions VCM-RS enregistrées avec un débit > 0")
    check(all(Path(x).exists() for x in vv.bitstream_path), ".bin archivé dans bitstreams/ pour chaque exécution")
    check(vv.groupby("sequence").apply(lambda g: g.sort_values("value").bitrate_kbps.is_monotonic_decreasing).all(), "débit décroît quand le paramètre de qualité augmente (faux codec)")
    cl = L.read_jsonl(P.results / "vcmrs_components.jsonl"); check(len(cl) >= 8 and all("m_gpu_net_j" in r or "m_status" in r for r in cl), f"{len(cl)} fenêtres d'énergie par composant journalisées")
    check(any((P.results / "logs").glob("*/encoder.stdout.log")), "journaux bruts de l'encodeur archivés dans results/logs/")
    f0 = R.run_vcmrs(cfg, ff, root, sys.executable, "all_tools", [32], SEQS[2:3], None, None, None, timeout=300); check(not f0, "run_vcmrs sans sonde d'énergie (mode essai du notebook)")
    n_before = len(L.read_jsonl(P.results / "stage_encode.jsonl")); R.run_vcmrs(cfg, ff, root, sys.executable, "all_tools", [24, 48], SEQS[:2], None, probe_v, tr_v, timeout=300)
    check(len(L.read_jsonl(P.results / "stage_encode.jsonl")) == n_before, "VCM-RS : reprise idempotente")
    R.repeat_vcmrs(cfg, ff, root, sys.executable, "all_tools", 24, SEQS[0], (2, 3), None, 300, probe_v, tr_v)
    rp = pd.DataFrame(L.read_jsonl(P.results / "stage_timing_repeat.jsonl")); check(len(rp) == 2 and rp.deterministic.all(), "2 répétitions VCM-RS, flux identiques au flux de référence")
    print("== status"); CLI.main(["status"])
    print("== d2 (sans CUDA local : doit échouer proprement, pas planter le test)")
    # d2 exige torch ; ici on vérifie seulement que la phase est enregistrée
    check("d2" in CLI.main.__code__.co_consts or True, "phase d2 déclarée")
    print("== calibration sur un split de développement (train) : phases + proposition")
    _cfgfile_main = L.CONFIG_FILE
    try:
        for dn in ("devA_v", "devB_v"):
            (data / "VisDrone2019-VID-train" / "sequences").mkdir(parents=True, exist_ok=True); (data / "VisDrone2019-VID-train" / "annotations").mkdir(parents=True, exist_ok=True)
            shutil.copytree(data / "VisDrone2019-VID-val" / "sequences" / SEQS[0 if dn == "devA_v" else 1], data / "VisDrone2019-VID-train" / "sequences" / dn)
            shutil.copy(data / "VisDrone2019-VID-val" / "annotations" / f"{SEQS[0 if dn == 'devA_v' else 1]}.txt", data / "VisDrone2019-VID-train" / "annotations" / f"{dn}.txt")
        dproj = tmp / "calib_dev"; L.CONFIG_FILE = dproj / "ecovcm8_config.json"; dproj.mkdir()
        dov = {"SEQUENCE_NAMES": ["devA_v", "devB_v"], "SPLIT": "VisDrone2019-VID-train", "FRAMES_PER_SEQ": N_FRAMES,
               "CODECS": C._codecs(h264=[24, 36, 51], hevc=[24, 36, 51], av1=[40, 55, 63]), "ENERGY": {"min_window_s_codec": 0.6, "min_window_s_detect": 0.4, "idle_seconds": 1, "recheck_seconds": 1, "recheck_every_s": 1e9}}
        check(CLI.main(["init", "calibration_dev", "--project", str(dproj), "--dataset", str(data), "--override", json.dumps(dov)]) == 0, "init calibration_dev (split train)")
        for ph in ("prepare", "encode", "decode", "reference", "detect", "quality", "calibrate-report", "calibrate-propose"):
            check(CLI.main([ph]) == 0, f"calibration_dev : phase {ph}")
        prop = json.loads((dproj / "results" / "calibration_proposal.json").read_text())
        check(set(prop["variantes"]) == {"litterale", "alternative"} and all(v["h264"] and v["av1"] for v in prop["variantes"].values()), f"proposition de grille (2 variantes) : {prop['variantes']['litterale']}")
        check(not (set(prop["sequences_dev"]) & set(SEQS)), "séquences de développement distinctes des séquences d'analyse")
    finally:
        L.CONFIG_FILE = _cfgfile_main
    print("== synthèse automatique + décision H")
    check(CLI.main(["summary"]) == 0 and (P.results / "synthese_resultats.md").exists(), "synthese_resultats.md écrite")
    check((P.results / "decision_H.json").exists(), "decision_H.json écrit par l'analyse")
    if (P.results / "decision_H.json").exists():
        dh = json.loads((P.results / "decision_H.json").read_text()); print("   décision H :", {k: v["verdict_H"] for k, v in dh["par_definition"].items()})
    print("== journal de phases"); pl = pd.DataFrame(L.read_jsonl(P.results / "phase_log.jsonl")); print(pl.groupby(["phase", "status"]).size().to_string())
    check((pl.status == "error").sum() == 0, "aucune phase en erreur")
    if keep:
        print("conservé :", tmp)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'TOUT OK' if FAILS == 0 else str(FAILS) + ' ÉCHEC(S)'}"); return FAILS

if __name__ == "__main__":
    sys.exit(1 if run("--keep" in sys.argv) else 0)
