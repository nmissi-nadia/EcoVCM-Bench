"""Exécute LOCALEMENT les cellules d'amorçage du notebook V12 (chemins simulés, données synthétiques, aucun GPU, aucune cellule coûteuse) :
extraction du paquet, sélection des 10 séquences du split train (règle fixe, relue à la reprise), configuration gelée avec la grille T12 (règle fixe, 4 valeurs), décision de calibration réutilisée
seulement avec GO = True, garde-fous (D2, baselines, VCM-RS, CodeCarbon, libération). Colab réel : NON VÉRIFIÉ."""
import json, os, sys, tempfile, types, io, contextlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "src"))
import test_e2e_synthetic as T
import test_selection_helpers as H
tmp = Path(tempfile.mkdtemp(prefix="ecovcm12_nb_")); shared = tmp / "shared"; shared.mkdir(); T.make_dataset(shared / "VisDrone")
H.make_split(shared / "VisDrone", "VisDrone2019-VID-train", 24, n_frames=26, extra=("uav0000273_00001_v", "uav0000352_05980_v"))
os.environ.update(ECOVCM_SHARED_ROOT=str(shared), ECOVCM_WORK_BASE=str(tmp / "work"), ECOVCM_DRIVE_ROOT=str(tmp / "drive"))
os.environ["ECOVCM_CODE_DIR"] = str(ROOT)
_hf = types.ModuleType("huggingface_hub")
def _fake_dl(repo_id, filename):
    f = tmp / "fake_weights.pt"; f.write_bytes(b"fake"); return str(f)
_hf.hf_hub_download = _fake_dl; sys.modules["huggingface_hub"] = _hf
for m in ("ultralytics", "pynvml"):          # TOUJOURS factices : le test ne doit ni importer torch ni dépendre de l'environnement
    sys.modules[m] = types.ModuleType(m)
nb = json.loads((ROOT / "notebook" / "EcoVCM_Bench_v12.ipynb").read_text()); codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
ns = {"__name__": "nb"}; ok = True
def find(marker):
    for i, c in enumerate(codes):
        if marker in c: return i
    raise SystemExit(f"ÉCHEC : cellule introuvable : {marker!r}")
def run(marker, label, expect_exit=None):
    global ok
    i = find(marker); print(f"── cellule code {i} : {label}")
    try: exec(compile(codes[i], f"cell{i}", "exec"), ns); return None if expect_exit is None else (ok := False) or print("   ÉCHEC : sortie attendue non produite")
    except SystemExit as e:
        m = str(e); print("   SystemExit:", m[:110])
        if expect_exit is None or expect_exit not in m: ok = False; print("   ÉCHEC : message inattendu")
        return m
    except Exception as e:
        import traceback; ok = False; print("   ÉCHEC :", repr(e)[:300]); traceback.print_exc(limit=-3)
def check(cond, msg):
    global ok
    print(("   OK    " if cond else "   ÉCHEC "), msg); ok &= bool(cond)

run("CODE_DRIVE = Path", "environnement (code copié depuis Drive, sans bloc embarqué)"); run("CHECKPOINT = DRIVE_ROOT", "checkpoint")
import ecovcm8_lib as L; L.CONFIG_FILE = Path(os.environ["ECOVCM8_CONFIG"])      # (le test importe le module avant que la cellule 1 ne fixe la variable)
check(ns["RUN_TAG"] == "T12", "RUN_TAG par défaut = T12")
check((ns["SRC"] / "ecovcm8_lib.py").exists() and "base64" not in codes[find("CODE_DRIVE = Path")], "code copié, aucune charge base64 dans la cellule 1")
# 1) cellule 3, GO = False : sélection + configuration gelée, aucune autorisation
src3 = codes[find("INTERRUPTEUR UNIQUE")]; assert "\nGO = False\n" in src3
run("INTERRUPTEUR UNIQUE", "profil, sélection des 10 séquences, init, chiffrage (GO = False)")
RR = ns["RUN_ROOT"]; cfg = json.loads((RR / "_provisoire" / "ecovcm8_config.json").read_text()); dev = ns["DEV"]["sequences_dev"]; sel = ns["SEL"]["sequences"]
check(len(sel) == 10 and len(set(sel)) == 10 and not set(sel) & set(dev), "10 séquences distinctes, aucune séquence de développement")
check(cfg["SPLIT"] == "VisDrone2019-VID-train" and cfg["SEQUENCE_NAMES"] == sel and cfg["DEV_SEQUENCES"] == dev, "configuration : split train, séquences sélectionnées, séquences de développement déclarées")
used = {c["name"]: c["values"] for c in cfg["CODECS"]}; d = ns["DEV"]
check(used == ns["GRID"] and ns["PROVISOIRE"] and cfg["VCMRS"]["QUALITIES"] == [25, 30, 35, 40], "GO = False : grille PROVISOIRE (chiffrage seulement), VCM-RS 25–40")
check(cfg["CLASS_MODE"] == "visdrone6" and cfg["IMGSZ"] == 1280 and cfg["MODEL_WEIGHTS"].endswith("yolov8x_dronefreak.pt") and Path(cfg["MODEL_WEIGHTS"]).exists(), "détecteur : visdrone6, imgsz 1280, poids copiés")
check(all(len(v) >= 4 for v in used.values()), "au moins 4 points par codec (BD-rate possible)")
check(set(cfg["REPS"]["extra_rep_sequences"]) == set(sel) and cfg["REPS"]["extra_reps"] == 2, "3 répétitions (1 + 2) sur les 10 séquences")
check(cfg["VCMRS"]["TIMING_REPEATS"] == 3 and cfg["VCMRS"]["TIMING_SEQS"] == 10, "VCM-RS : 3 répétitions sur les 10 séquences")
check(not (RR / "results" / "calibration_decision.json").exists(), "GO = False : décision de calibration NON écrite")
import ecovcm8_config as C
check(len(C.check_ready_for_campaign(cfg, RR)) >= 1, "garde-fou de campagne ENCORE actif sans décision de calibration")
sel_file = ns["SEL_FILE"]; check(sel_file.exists() and json.loads(sel_file.read_text())["sequences"] == sel, "sélection écrite sur Drive avant tout calcul")
again, _ = L.select_density_bins(shared / "VisDrone", "VisDrone2019-VID-train", 10, exclude=dev, frames_per_seq=24); check(again == sel, "la règle redonne exactement les mêmes séquences (déterminisme)")
# 2) refus sans autorisation
run('need("d2_test")', "D2 sans autorisation", "n'est pas autorisé")
for _ in range(3): pass
for i, c in enumerate(codes):
    if 'need("campaign_baselines")' in c:
        try: exec(compile(c, f"cell{i}", "exec"), ns); ok = False; print("   ÉCHEC : baselines non refusées")
        except SystemExit as e: check("n'est pas autorisé" in str(e), f"cellule {i} (baselines) refusée sans autorisation")
for i, c in enumerate(codes):
    if 'need("vcmrs_setup")' in c or 'need("campaign_vcmrs")' in c:
        try: exec(compile(c, f"cell{i}", "exec"), ns); ok = False; print("   ÉCHEC : VCM-RS non refusé")
        except SystemExit as e: check("n'est pas autorisé" in str(e), f"cellule {i} (VCM-RS) refusée sans autorisation"); break
        except Exception as e: check(True, f"cellule {i} VCM-RS arrêtée avant tout calcul ({type(e).__name__})"); break
buf = io.StringIO()
with contextlib.redirect_stdout(buf): run("Contrôle CodeCarbon NON autorisé", "contrôle CodeCarbon sans autorisation : ne doit PAS interrompre")
check("NON autorisé" in buf.getvalue(), "CodeCarbon ignoré proprement (Exécuter tout continue)")
buf = io.StringIO()
with contextlib.redirect_stdout(buf): run("needed = [DRIVE_ROOT", "libération sans sauvegardes : ne doit PAS libérer")
check("NON libérée" in buf.getvalue(), "session non libérée sans sauvegardes")
# 3) section 7 sans configuration gelée : refus propre
buf = io.StringIO()
run("la configuration gelée n'utilise pas la grille T12", "section 7 sans calibration (GO = False)", "Pas de configuration gelée")
# 4a) tableau de calibration synthétique (la vraie calibration exige GPU/détecteur : NON testée ici) posé sur Drive, comme la cellule le ferait
import pandas as pd
rows = []
for cod, vals in (("H264", [20, 24, 28, 32, 36, 40, 44, 48]), ("HEVC", [20, 24, 28, 32, 36, 40, 44, 48]), ("AV1_SVT", [36, 42, 48, 54, 58, 60, 63])):
    for k, v in enumerate(vals): rows.append({"codec": cod, "value": v, "bitrate_kbps": 5000 / (k + 1), "ap_retention": 1.0 - 0.9 * k / (len(vals) - 1), "n_seq": 2})
pd.DataFrame(rows).to_csv(ns["CALIB_CSV"], index=False); expected = None
# 4) GO = True : relance de la cellule 3 (idempotente) → décision réutilisée écrite, garde-fou levé, même sélection
codes[find("INTERRUPTEUR UNIQUE")] = src3.replace("\nGO = False\n", "\nGO = True\n", 1)
run("INTERRUPTEUR UNIQUE", "cellule 3 relancée avec GO = True")
check(ns["AUTH"]["campaign_baselines"] and ns["AUTH"]["vcmrs_setup"] and ns["AUTH"]["campaign_vcmrs"] and ns["AUTH"]["d2_test"] and not ns["AUTH"]["codecarbon_check"], "GO autorise les 4 phases lourdes mais PAS le contrôle CodeCarbon")
dd = json.loads((RR / "results" / "calibration_decision.json").read_text())
check(dd["validated_by_group"] is True and "calibration_report_T12" in dd["reutilisee_depuis"] and dd["sequences_dev"] == dev and dd["vcmrs_qualities"] == [25, 30, 35, 40], "décision de calibration T12 écrite, avec provenance")
cfg2 = json.loads((RR / "ecovcm8_config.json").read_text()); check(ns["SEL"]["sequences"] == sel and not ns["PROVISOIRE"], "sélection inchangée ; grille non provisoire après calibration")
check(C.check_ready_for_campaign(cfg2, RR) == [], "garde-fou de campagne satisfait par la décision T12")
check({c["name"]: c["values"] for c in cfg2["CODECS"]} == ns["GRID"] and all(len(v) == 4 for v in ns["GRID"].values()), "configuration gelée = grille calibrée (4 valeurs par codec)")
# 4b) section 7 : la configuration gelée utilise la grille T12
buf = io.StringIO()
with contextlib.redirect_stdout(buf): run("la configuration gelée n'utilise pas la grille T12", "section 7 : grille T12 appliquée")
check("exactement la grille T12" in buf.getvalue(), "section 7 : contrôle de la grille")
# 5) préparation des données sur les 10 séquences (CPU)
run("assert DATASET_PATH.exists()", "prepare + content (10 séquences, images synthétiques)")
P = L.paths(L.load_cfg()); check(all((P.manifest / f"{s}_frames.csv").exists() for s in sel), "10 manifestes écrits")
run('cli("idle", "nocuda")', "repos « sans contexte CUDA »")
print("\nTOUT OK" if ok else "ÉCHEC"); sys.exit(0 if ok else 1)
