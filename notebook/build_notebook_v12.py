"""build_notebook_v12.py — génère EcoVCM_Bench_v12.ipynb (JSON écrit à la main : une cellule = une tâche). Le notebook ne contient aucune logique scientifique :
tout est dans src/ (testé) ; chaque phase lourde est un PROCESSUS séparé (ecovcm8_cli.py). Aucune cellule coûteuse ne démarre sans un drapeau AUTH[...] mis à True
par une personne (« le silence n'est jamais une autorisation »). Si une cellule échoue : corriger CETTE cellule ici (générateur), la relancer seule (reprise automatique)."""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V7 = HERE / "v7_cells"
cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})

def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(True)})

def v7(name, header=""):
    return header + (V7 / f"{name}_v7_body.py").read_text(encoding="utf-8")

HDR = """import os, sys, json, re, shlex, shutil, subprocess, time, tarfile, zipfile, hashlib, tempfile
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(SRC))
import ecovcm8_lib as L, vcmrs_tools as T
cfg = L.load_cfg(); P = L.paths(cfg); VC = cfg["VCMRS"]
"""
HDR_VC = HDR + """rt = P.results / "vcmrs_root.txt"
root = Path(rt.read_text()) if rt.exists() else None
py = (P.results / "vcmrs_python.txt").read_text() if (P.results / "vcmrs_python.txt").exists() else None
need("vcmrs_setup")
"""

# ═════════════════════════════════════════════ 0
md("""
# EcoVCM-Bench **V12 / run T12** — même benchmark, **détecteur entraîné sur VisDrone** (YOLOv8x), grille de qualité **recalibrée** sur des séquences de développement — comparaison d'encodeurs ouverts pour la vision par machine (VisDrone-VID, Colab T4)
Auteurs du projet : Nadia Nmissi, Siham Elkhassal — encadrant : Othmane Alaoui Fdili.

**Question.** Quel encodeur offre le meilleur compromis entre précision machine (AP50), débit et énergie, et cette préférence dépend-elle du contenu, du point de fonctionnement et de la plateforme ?

**Pourquoi V12.** En T10, le détecteur YOLOv8n (poids COCO) avait un AP50 très bas sur la source (médiane 0,158 ; 7 séquences sur 10 sous 0,20), donc les rapports de précision étaient bruités. Des tests sans encodage (notebooks `test1…test5`) ont montré qu'un détecteur entraîné sur VisDrone-DET donne un AP50 source 2 à 3 fois plus élevé (même métrique, mêmes 6 étiquettes) et que le choix se fait sur plusieurs critères (voir `docs/AMENDEMENT_V12_DETECTEUR.md`).

**Ce qui change par rapport à T10 (et RIEN d'autre)**
1. **Détecteur** : YOLOv8x VisDrone (imgsz 1280), **un seul pour tous les encodeurs**. Les 10 classes VisDrone sont projetées sur les **mêmes 6 étiquettes** que l'article (person = pedestrian + people ; bicycle ; car ; truck ; bus ; motorcycle) : l'AP50 reste comparable à T10.
2. **Grille de qualité** : recalibrée sur 2 séquences de **développement** avec ce détecteur, par la **même règle fixe** que T10 (rétention la plus proche de 95 / 90 / 80 / 50 % de l'AP50 source). VCM-RS : qualités fixées *a priori* (25, 30, 35, 40), décalées d'un cran vers la haute qualité parce que la rétention baisse plus vite avec ce détecteur (test 5, H.264).
3. **Figures ajoutées** : F11 (précision par réglage et par encodeur), F12 (AP50 source par séquence), F13 (énergie par étape : encodage / décodage / détection).
4. **Code** : dossier `ecovcm_v12/` posé sur Drive et copié dans la session (plus de gros bloc embarqué dans le notebook).
Tout le reste est identique à T10 : mêmes 10 séquences (sélection de T10 relue), mêmes encodeurs, 24 images par séquence, 640×360, AP50 maison, énergie (GPU mesuré, CPU modélisé), fenêtres, analyses, règle H.

**Ce qui n'est PAS vérifié (à lire avant de lancer)**
- Le détecteur a été choisi après avoir vu les résultats sans encodage des 10 séquences de T10 (post hoc ; règle multi-critères écrite dans l'amendement). Les poids sont entraînés sur VisDrone-DET ; un recouvrement avec les scènes de VisDrone-VID n'est pas vérifié. Licences des poids : non relues.
- Les notebooks de test n'ont mesuré la rétention avec le nouveau détecteur que pour H.264 (YOLOv8n et ENOT), pas pour YOLOv8x ni pour VCM-RS. Le coût de détection (YOLOv8x, 1280) est plus élevé que celui de T10 : le chiffrage de la cellule 3 le **sous-estime**.
- Ce notebook n'a pas tourné sur Colab : les tests locaux (données synthétiques, détecteur factice) valident la plomberie, pas la science.

**Comment utiliser ce notebook**
1. Poser le dossier `ecovcm_v12/` (src, configs, docs) dans le dossier partagé Drive (`EcoVCM_Colab`), à côté de `VisDrone/` et de `VCM-RS-clean.tar.gz`.
2. **Une cellule = une tâche**, dans l'ordre. Chaque phase lourde est un **processus séparé** et se **reprend toute seule** (Drive).
3. **Aucune cellule coûteuse ne démarre sans autorisation** : `GO = False` par défaut ; mettre `GO = True` après avoir lu le chiffrage, puis relancer la cellule 3.
4. Ne jamais ouvrir deux copies du notebook en même temps. Le noyau n'importe jamais torch (pas de contexte CUDA pendant les mesures de codecs).
5. Rien n'est choisi sur le test : la grille se calibre sur des séquences de **développement**.
6. Aucun mot de passe, jeton ou clé dans ce notebook.
""")

# ═════════════════════════════════════════════ 1
md("## 1. Environnement, Drive, code V8")
code(r'''
import os, sys, json, shutil, subprocess, time, zipfile, threading
from pathlib import Path
import pandas as pd
try:
    from google.colab import drive
    IN_COLAB = True; drive.mount("/content/drive")
except Exception:
    IN_COLAB = False

DRIVE_ROOT  = Path(os.environ.get("ECOVCM_DRIVE_ROOT",  "/content/drive/MyDrive/EcoVCM_V8_Results"))
SHARED_ROOT = Path(os.environ.get("ECOVCM_SHARED_ROOT", "/content/drive/MyDrive/EcoVCM_Colab"))
DATASET_PATH   = Path(os.environ.get("ECOVCM_DATASET_ROOT",  str(SHARED_ROOT / "VisDrone")))
VCMRS_ARCHIVE  = Path(os.environ.get("ECOVCM_VCMRS_ARCHIVE", str(SHARED_ROOT / "VCM-RS-clean.tar.gz")))
V7_CSV         = SHARED_ROOT / "benchmark_results_v7.csv"          # optionnel : contrôle de reproduction V7
BASE = Path(os.environ.get("ECOVCM_WORK_BASE", "/content"))
# UN NOM PAR ESSAI : une configuration gelée n'est jamais écrasée. Changer de profil (smoke → A_minimum…) = changer ce nom.
RUN_TAG = os.environ.get("ECOVCM_RUN_TAG", "T12")    # "T12" = ce run (détecteur VisDrone). Les runs T10, T10X et V9 ne sont ni lus en écriture ni modifiés. Nouvel essai = nouveau nom.
RUN_ROOT  = BASE / f"ecovcm_run_v8_{RUN_TAG}"; CODE_ROOT = BASE / "ecovcm_v8"; SRC = CODE_ROOT / "src"
DRIVE_ROOT.mkdir(parents=True, exist_ok=True) if IN_COLAB else None
if IN_COLAB and not DATASET_PATH.exists():            # auto-détection du dossier partagé contenant VisDrone
    for p in Path("/content/drive/MyDrive").iterdir():
        if p.is_dir() and (p / "VisDrone").exists():
            SHARED_ROOT = p; DATASET_PATH = p / "VisDrone"
            VCMRS_ARCHIVE = next((p / n for n in ("VCM-RS-clean.tar.gz", "VCM-RS-main.zip") if (p / n).exists()), VCMRS_ARCHIVE)
            V7_CSV = p / "benchmark_results_v7.csv"; print("Dossier partagé détecté :", p); break
# ── Code du projet : dossier ecovcm_v12/ posé sur Drive, copié ici (code lisible, aucun bloc embarqué) ──
CODE_DRIVE = Path(os.environ.get("ECOVCM_CODE_DIR", str(SHARED_ROOT / "ecovcm_v12")))
assert (CODE_DRIVE / "src").exists(), f"dossier du code introuvable : {CODE_DRIVE}/src (poser le dossier ecovcm_v12 sur Drive, voir le début du notebook)"
if CODE_ROOT.exists(): shutil.rmtree(CODE_ROOT)
shutil.copytree(CODE_DRIVE, CODE_ROOT, ignore=shutil.ignore_patterns("__pycache__", "*.ipynb", ".git"))
print("Code copié :", sum(1 for _ in (CODE_ROOT / "src").glob("*.py")), "modules dans", SRC)
assert SRC.exists(), "dossier src/ introuvable après copie"
sys.path.insert(0, str(SRC)); RUN_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["ECOVCM8_CONFIG"] = str(RUN_ROOT / "ecovcm8_config.json")

need_pip = []
for mod, pip in [("ultralytics", "ultralytics"), ("skimage", "scikit-image"), ("pynvml", "nvidia-ml-py"), ("psutil", "psutil"), ("cv2", "opencv-python-headless"), ("pycocotools", "pycocotools"), ("scipy", "scipy"), ("huggingface_hub", "huggingface_hub")]:
    import importlib.util
    try: _found = importlib.util.find_spec(mod) is not None
    except (ValueError, ImportError): _found = mod in sys.modules
    if not _found: need_pip.append(pip)      # find_spec : ne PAS importer (ultralytics importerait torch et créerait un contexte CUDA)
if need_pip: subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", *need_pip]); print("Installé :", need_pip)
if not shutil.which("ffmpeg"): subprocess.run("apt-get -qq update && apt-get -qq install -y ffmpeg", shell=True)
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version,pstate --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip() or "GPU NVIDIA absent")
print("ffmpeg :", subprocess.run("ffmpeg -hide_banner -version | head -1", shell=True, capture_output=True, text=True).stdout.strip())
assert "torch" not in sys.modules, "torch ne doit pas être importé dans ce noyau (contexte CUDA interdit pendant les mesures codec)"

def cli(*args, config=None, check=True):
    """Lance une phase dans un PROCESSUS séparé (sortie affichée en direct)."""
    env = dict(os.environ, PYTHONWARNINGS="ignore"); env["ECOVCM8_CONFIG"] = str(config or os.environ["ECOVCM8_CONFIG"])
    p = subprocess.Popen([sys.executable, str(SRC / "ecovcm8_cli.py"), *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=str(RUN_ROOT))
    for line in p.stdout: print(line, end="")
    rc = p.wait()
    if check and rc != 0: raise RuntimeError(f"phase « {args[0]} » terminée avec le code {rc} : lire le message ci-dessus ; corriger cette cellule seulement, puis la relancer (reprise automatique).")
    return rc
''')

# ═════════════════════════════════════════════ 2
md("## 2. Sauvegarde (checkpoint sur Drive) et reprise automatique")
code(r'''
CHECKPOINT = DRIVE_ROOT / f"ecovcm8_checkpoint_{RUN_TAG}.zip"
KEEP = ("results", "manifest", "gt", "bitstreams")
def save_checkpoint():
    """Zip de results/, manifest/, gt/, bitstreams/ (flux, journaux, échantillons NVML bruts) + configuration. Écrit .tmp puis remplace."""
    DRIVE_ROOT.mkdir(parents=True, exist_ok=True); tmp = CHECKPOINT.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in KEEP:
            for f in (RUN_ROOT / folder).rglob("*"):
                if f.is_file(): zf.write(f, f.relative_to(RUN_ROOT))
        cf = RUN_ROOT / "ecovcm8_config.json"
        if cf.exists(): zf.write(cf, cf.name)
    tmp.replace(CHECKPOINT); print("Checkpoint :", CHECKPOINT, round(CHECKPOINT.stat().st_size / 2**20, 1), "Mo")

def restore_checkpoint():
    if CHECKPOINT.exists() and not (RUN_ROOT / "results" / "phase_log.jsonl").exists():
        zipfile.ZipFile(CHECKPOINT).extractall(RUN_ROOT); print("Checkpoint restauré :", CHECKPOINT)
    else:
        print("Aucun checkpoint à restaurer (premier lancement, ou travail déjà présent sur ce runtime).")
restore_checkpoint()

# Garde-fou d'inactivité (libère Colab après 15 min sans charge CPU/GPU, après sauvegarde) : évite de payer du GPU qui ne fait rien.
AUTO_RELEASE, IDLE_RELEASE_MIN = True, 15
if IN_COLAB and AUTO_RELEASE:
    import psutil
    _st = {"stop": False, "since": None}
    def _loop():
        psutil.cpu_percent(None)
        while not _st["stop"]:
            time.sleep(30); busy = psutil.cpu_percent(None) > 5
            try:
                g = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.split(); busy = busy or (float(g[0]) > 5 if g else False)
            except Exception: pass
            if busy: _st["since"] = None
            elif _st["since"] is None: _st["since"] = time.time()
            elif time.time() - _st["since"] >= IDLE_RELEASE_MIN * 60:
                _st["stop"] = True
                try: save_checkpoint()
                except Exception as e: print("Checkpoint échoué :", e)
                try:
                    from google.colab import runtime; runtime.unassign()
                except Exception: pass
                return
    threading.Thread(target=_loop, daemon=True).start(); print(f"Garde-fou : libération automatique après {IDLE_RELEASE_MIN} min d'inactivité.")
''')

# ═════════════════════════════════════════════ 3
md("""
## 3. Détecteur, autorisations, calibration de la grille, profil et chiffrage
Cette cellule : (1) **charge le détecteur** (poids copiés sur Drive pour que la reprise après coupure fonctionne) ; (2) **relit les 10 séquences de T10** (même sélection) ; (3) si `GO = True`, **calibre la grille de qualité** sur 2 séquences de **développement** avec CE détecteur, par la règle fixe de T10 (rétention la plus proche de 95 / 90 / 80 / 50 %) — environ 15 à 25 min de T4, énergie désactivée ; (4) gèle la configuration ; (5) affiche le chiffrage.
**Marche à suivre** : lancer avec `GO = False` (rien de coûteux) → lire → `GO = True` → relancer cette cellule → « Exécuter tout ».
""")
code(r'''
PROFILE = "B_recommended"
# ── INTERRUPTEUR UNIQUE ─────────────────────────────────────────────────────────────────────────────
# GO = False : rien de coûteux ne démarre. GO = True : « j'ai lu le chiffrage, le groupe est d'accord » ; autorise la calibration, le test D2, les campagnes et l'installation VCM-RS.
GO = False
CODECARBON_CHECK = False      # contrôle croisé CodeCarbon (section 11a) : secondaire, non refait par défaut
AUTH = {"calibration": GO, "d2_test": GO, "campaign_baselines": GO, "vcmrs_setup": GO, "campaign_vcmrs": GO, "codecarbon_check": CODECARBON_CHECK}
RELEASE_SESSION = True        # True : la dernière cellule sauvegarde puis libère la session Colab
def need(name):
    if not AUTH.get(name): raise SystemExit(f"⛔ « {name} » n'est pas autorisé : lire le chiffrage, obtenir l'accord du groupe, puis GO = True dans la cellule 3 (et la relancer).")

import ecovcm8_config as C, ecovcm8_lib as L

# ── 3a. Détecteur : UN SEUL pour tous les encodeurs ──────────────────────────────────────────────────────────────
DETECTOR_NAME = "yolov8x_dronefreak"      # choix post hoc, règle multi-critères : docs/AMENDEMENT_V12_DETECTEUR.md (autres choix possibles : yolov8n_dronefreak, yolov8s_enot)
DETECTORS = {
    "yolov8x_dronefreak": {"repos": ["dronefreak/visdrone-yolov8x", "dronefreak/yolov8x-visdrone"], "file": "best.pt", "imgsz": 1280},
    "yolov8n_dronefreak": {"repos": ["dronefreak/visdrone-yolov8n", "dronefreak/yolov8n-visdrone"], "file": "best.pt", "imgsz": 1280},
    "yolov8s_enot":       {"repos": ["ENOT-AutoDL/yolov8s_visdrone"], "file": "baseline_enot/weights/best.pt", "imgsz": 928}}
spec = DETECTORS[DETECTOR_NAME]
W_DRIVE = DRIVE_ROOT / "models" / f"{DETECTOR_NAME}.pt"; W_RUN = RUN_ROOT / "models" / f"{DETECTOR_NAME}.pt"
W_DRIVE.parent.mkdir(parents=True, exist_ok=True); W_RUN.parent.mkdir(parents=True, exist_ok=True)
if not W_DRIVE.exists():
    from huggingface_hub import hf_hub_download
    _got = None
    for _repo in spec["repos"]:
        try: _got = hf_hub_download(repo_id=_repo, filename=spec["file"]); print("poids téléchargés :", _repo); break
        except Exception as e: print("échec", _repo, "->", type(e).__name__)
    assert _got, "poids introuvables : ouvrir la page Hugging Face du modèle et corriger le nom du dépôt dans DETECTORS"
    shutil.copy2(_got, W_DRIVE); print("poids copiés sur Drive :", W_DRIVE)
shutil.copy2(W_DRIVE, W_RUN)
DET = {"MODEL_WEIGHTS": str(W_RUN), "CLASS_MODE": "visdrone6", "IMGSZ": spec["imgsz"], "DETECTOR_NAME": DETECTOR_NAME}
print("Détecteur :", DET)

# ── 3b. Séquences d'analyse : EXACTEMENT les 10 de T10 (fichier de sélection fixé avant T10) ──────────────────────────
DEV = json.loads((CODE_ROOT / "configs" / "calibration_decision_V9.json").read_text(encoding="utf-8"))     # séquences de développement (2) validées en V9
SPLIT_ANALYSE, N_ANALYSE = "VisDrone2019-VID-train", 10
SEL_FILE = DRIVE_ROOT / "selection_sequences_T10.json"
if SEL_FILE.exists():
    SEL = json.loads(SEL_FILE.read_text(encoding="utf-8")); print("Sélection de T10 relue depuis Drive (mêmes 10 séquences).")
else:
    _names, _tab = L.select_density_bins(DATASET_PATH, SPLIT_ANALYSE, N_ANALYSE, exclude=DEV["sequences_dev"], frames_per_seq=24)   # même règle fixe que T10
    SEL = {"regle": "docs/AMENDEMENT_V10_TRAIN10.md", "split": SPLIT_ANALYSE, "exclues_dev": DEV["sequences_dev"], "n_candidates": int(len(_tab)), "sequences": _names, "table": json.loads(_tab.to_json(orient="records"))}
    SEL_FILE.write_text(json.dumps(SEL, indent=1, ensure_ascii=False), encoding="utf-8"); print("Sélection recalculée par la règle fixe et écrite :", SEL_FILE.name)
_seq = SEL["sequences"]
assert len(_seq) == N_ANALYSE and not set(_seq) & set(DEV["sequences_dev"]), "10 séquences d'analyse, aucune séquence de développement"
print(f"{N_ANALYSE} séquences :", [x[-14:] for x in _seq], "| développement :", DEV["sequences_dev"])

# ── 3c. Calibration de la grille AVEC ce détecteur (séquences de développement, énergie désactivée) ────────────────────
DEV_ROOT = RUN_ROOT / "calib_dev"; DEV_CFG = DEV_ROOT / "ecovcm8_config.json"; CALIB_CSV = DRIVE_ROOT / f"calibration_report_{RUN_TAG}.csv"
if CALIB_CSV.exists():
    print("Calibration déjà faite (tableau sur Drive) : relu, rien n'est relancé.")
elif AUTH["calibration"]:
    DEV_ROOT.mkdir(parents=True, exist_ok=True)
    _dov = {"SEQUENCE_NAMES": DEV["sequences_dev"], "SPLIT": DEV["split_dev"], **DET}
    cli("init", "calibration_dev", "--project", DEV_ROOT, "--dataset", DATASET_PATH, "--override", json.dumps(_dov), config=DEV_CFG)
    for _ph in ("prepare", "encode", "decode", "reference", "detect", "quality", "calibrate-report"):
        cli(_ph, config=DEV_CFG)
    shutil.copy2(DEV_ROOT / "results" / "calibration_report.csv", CALIB_CSV); print("tableau de calibration copié sur Drive :", CALIB_CSV.name)
else:
    print("GO = False : calibration NON lancée (≈ 15 à 25 min de T4). Mettre GO = True puis relancer cette cellule.")
PROVISOIRE = not CALIB_CSV.exists()
if PROVISOIRE:      # GO = False : grille PROVISOIRE (tableau de T10, détecteur COCO) uniquement pour afficher le chiffrage ; AUCUNE décision n'est écrite
    GRID = L.grid_from_dev_table(CODE_ROOT / "configs" / "calibration_dev_table_V9.csv"); print("⚠ GRILLE PROVISOIRE (T10) pour le chiffrage seulement :", GRID)
else:
    _tab_cal = pd.read_csv(CALIB_CSV); print("\nTableau de calibration (médiane des 2 séquences de développement) :"); print(_tab_cal.round(3).to_string(index=False))
    GRID = L.grid_from_dev_table(CALIB_CSV)           # règle FIXE de T10 : valeur dont la rétention est la plus proche de 95 / 90 / 80 / 50 %
assert set(GRID) == {"H264", "HEVC", "AV1_SVT"} and all(len(v) == 4 for v in GRID.values()), f"grille inattendue : {GRID}"
VCMRS_Q = [25, 30, 35, 40]                        # a priori (non calibré), décalé d'un cran vers la haute qualité par rapport à T10 (30–45)
print("Grille T12 (règle fixe, détecteur", DETECTOR_NAME + ") :", GRID, "| VCM-RS qualités :", VCMRS_Q, "(a priori)")

# ── 3d. Configuration gelée ──────────────────────────────────────────────────────────────────────────────────────────────────
OVERRIDES = {"SPLIT": SPLIT_ANALYSE, "SEQUENCE_NAMES": _seq, "DEV_SEQUENCES": DEV["sequences_dev"],
             "CODECS": C._codecs(GRID["H264"], GRID["HEVC"], GRID["AV1_SVT"]),
             "REPS": {"main": 1, "extra_reps": 2, "extra_rep_sequences": list(_seq)},     # 3 répétitions sur les 10 séquences (baselines)
             "VCMRS": {"QUALITIES": VCMRS_Q, "TIMING_REPEATS": 3, "TIMING_SEQS": N_ANALYSE}, **DET}
# GO = False : configuration PROVISOIRE écrite à part (_provisoire/), pour le chiffrage seulement ; la configuration gelée du run n'existe qu'après la calibration
PROJ = RUN_ROOT / "_provisoire" if PROVISOIRE else RUN_ROOT; CFG_FILE = PROJ / "ecovcm8_config.json"; PROJ.mkdir(parents=True, exist_ok=True)
cli("init", PROFILE, "--project", PROJ, "--dataset", DATASET_PATH, "--vcmrs-archive", VCMRS_ARCHIVE, "--override", json.dumps(OVERRIDES), config=CFG_FILE)
(RUN_ROOT / "results").mkdir(exist_ok=True)
if GO and not PROVISOIRE:
    _d = {"validated_by_group": True, "variante": "T12 : grille recalibrée avec le détecteur " + DETECTOR_NAME + ", règle fixe de T10 (docs/AMENDEMENT_V12_DETECTEUR.md)",
          "h264": GRID["H264"], "hevc": GRID["HEVC"], "av1": GRID["AV1_SVT"], "vcmrs_qualities": VCMRS_Q, "sequences_dev": DEV["sequences_dev"], "split_dev": DEV["split_dev"],
          "detecteur": DET, "note": "QP VCM-RS non calibrés (a priori)", "reutilisee_depuis": f"calibration sur Drive : {CALIB_CSV.name}", "confirmee_par": "GO = True (cellule 3)"}
    (RUN_ROOT / "results" / "calibration_decision.json").write_text(json.dumps(_d, indent=2, ensure_ascii=False), encoding="utf-8")
else:
    print("Décision de calibration NON écrite (GO = False) : rien de coûteux ne peut démarrer.")
if PROVISOIRE: print("⚠ Les chiffres ci-dessous utilisent la grille PROVISOIRE ; la grille réelle sera calibrée après GO = True.")
cli("cost", config=CFG_FILE)
print("⚠ Ce chiffrage utilise les temps de détection de YOLOv8n à 640 (V7) : avec YOLOv8x à 1280, la détection coûte plus cher (SOUS-ESTIMÉ). Calibration dev (≈ 15 à 25 min) non incluse.")
if not PROVISOIRE: cli("status")
''')


# ═════════════════════════════════════════════ 4
md("## 4. Préparation des données (CPU, rapide) — les 10 séquences sélectionnées, images ≤ 640 px, source commune yuv420p")
code(r'''
assert DATASET_PATH.exists(), f"VisDrone introuvable : {DATASET_PATH}"
cli("prepare")
cli("content")          # descripteurs de contenu (mouvement, tailles d'objets à la résolution de travail)
''')

# ═════════════════════════════════════════════ 5
md("## 5. Repos énergétique « sans contexte CUDA » (30 s, informatif)")
code(r'''
cli("idle", "nocuda")
''')

# ═════════════════════════════════════════════ 6
md("""
## 6. Test D2 (≈ 4 min, **autorisation requise**) — le contexte CUDA explique-t-il le défaut B1 ?
Critère écrit avant calcul : puissance GPU **nette médiane < 2 W** pour un encodeur CPU. Le test mesure un encodage x264 sans puis avec contexte CUDA vide.
""")
code(r'''
if (RUN_ROOT / "results" / "d2_context_test.json").exists(): print("Test D2 déjà fait : résultat conservé.")
else:
    need("d2_test"); cli("d2")
print(json.dumps(json.load(open(RUN_ROOT / "results" / "d2_context_test.json"))["median_net_w"], indent=1))
save_checkpoint()
''')

# ═════════════════════════════════════════════ 7
md("""
## 7. Grilles : **4 valeurs par codec, règle fixe sur le tableau de développement (calibré avec le nouveau détecteur)**
Le tableau de calibration vient des 2 séquences de **développement** (hors des 10 d'analyse), mesuré avec le détecteur de ce run. La règle est celle de T10 : pour chaque codec, la valeur dont la rétention d'AP50 est la plus proche de 95 / 90 / 80 / 50 %. Les qualités VCM-RS sont fixées a priori (25, 30, 35, 40).
""")
code(r'''
if not (RUN_ROOT / "ecovcm8_config.json").exists(): raise SystemExit("⛔ Pas de configuration gelée : GO = True dans la cellule 3 (calibration), puis la relancer.")
print("Séquences de développement (exclues de l'analyse) :", DEV["sequences_dev"])
print("Grille T12 :", GRID, "| VCM-RS qualités", VCMRS_Q, "(a priori)")
_used = {c["name"]: c["values"] for c in json.loads((RUN_ROOT / "ecovcm8_config.json").read_text())["CODECS"]}
assert _used == GRID, "la configuration gelée n'utilise pas la grille T12"
print("✔ la configuration gelée utilise exactement la grille T12 ; répétitions :", json.loads((RUN_ROOT / "ecovcm8_config.json").read_text())["REPS"]["extra_reps"] + 1, "sur", len(_seq), "séquences.")
save_checkpoint()
''')

md("""
### Reprise : la campagne est-elle déjà faite ?
Cette cellule ne calcule rien : elle compte ce qui existe. Si l'encodage et le décodage sont **complets** (ex. 286/286) et si la détection a des lignes VCM-RS, **passez directement à la section 11** (les sections 8, 9 et 10 sont inutiles : le venv VCM-RS n'existe plus dans une nouvelle session et réinstaller coûte ≈ 25 min).
""")
code(r'''
cli("status")
R = RUN_ROOT / "results"
def _n(f, pred=lambda r: True):
    p = R / f
    return sum(1 for line in open(p, encoding="utf-8") if line.strip() and pred(json.loads(line))) if p.exists() else 0
print("lignes de détection (toutes) :", _n("stage_detect.jsonl"), "| dont VCM-RS :", _n("stage_detect.jsonl", lambda r: "VCMRS" in json.dumps(r)))
print("→ Si tout est complet : section 11. Sinon : sections 8, 9, 10 (chacune demande son autorisation AUTH).")
''')

# ═════════════════════════════════════════════ 8
md("""
## 8. Campagne baselines FFmpeg — 8a encodage, 8b décodage, 8c références + détection + qualité (**autorisation requise**)
Les phases 8a et 8b ne créent **aucun contexte CUDA**. La détection (8c) est un processus séparé qui mesure son propre repos « détecteur chargé ».
""")
code(r'''
need("campaign_baselines")
cli("encode"); save_checkpoint()
''')
code(r'''
need("campaign_baselines")
cli("decode"); save_checkpoint()
''')
code(r'''
need("campaign_baselines")
cli("reference"); cli("detect"); cli("quality"); save_checkpoint()
''')

# ═════════════════════════════════════════════ 9
md("""
## 9. VCM-RS (logiciel de référence MPEG VCM) — installation (**autorisation `vcmrs_setup` requise : téléchargements**)
Étapes reprises de V7 (qui les a exécutées), avec les imports V8 : 9a archive + audit, 9b environnement Python 3.10 isolé, 9c sonde d'énergie par composant, 9d correctifs + VTM, 9e poids, 9f modules manquants, 9g test de fumée.
Les sources VCM-RS modifiées sont sauvegardées avant correctif (`*.ecovcm.bak`, `*.ecovcm_original`) et les correctifs sont listés dans le rapport.
""")
code(v7("c23", HDR + "need('vcmrs_setup')\n"))
code(v7("c25", HDR_VC))
code(v7("c27", HDR_VC + "import shlex\nRUN_ROOT = Path(RUN_ROOT)\n"))
code(HDR_VC + r'''
import ecovcm8_energy as EN, ecovcm_component_probe as CP
site = subprocess.run([py, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"], capture_output=True, text=True).stdout.strip()
for mod in (EN, CP):                      # la sonde V8 est importée par le code VCM-RS instrumenté, dans le processus VCM-RS
    src = Path(mod.__file__)
    for dst in (Path(site), Path(P.project), root):
        dst.mkdir(parents=True, exist_ok=True)
        if src.resolve() != (dst / src.name).resolve(): shutil.copy2(src, dst / src.name)
chk = subprocess.run([py, "-c", "import ecovcm_component_probe, ecovcm8_energy; print('import OK :', ecovcm_component_probe.__file__)"], capture_output=True, text=True, cwd="/tmp")
print(chk.stdout or chk.stderr[-800:])
''')
code(v7("c32", HDR_VC + "RUN_ROOT = Path(RUN_ROOT)\n"))
code(v7("c34", HDR_VC))
code(v7("c36", HDR_VC + "env = {**os.environ}\n"))
code(HDR_VC + r'''
# 9g. Test de fumée par niveau : 1 séquence, 1 QP, SANS mesure d'énergie ; PSNR_Y minimal exigé (VC["MIN_PSNR_DB"]) ; niveau écarté sinon.
import ecovcm8_runs as R, numpy as np
chres = T.component_choices(py, root); ch = chres["options"]; (P.results / "vcmrs_choices.json").write_text(json.dumps(ch, indent=2))
ff = L.setup_ffmpeg(cfg); sel = cfg["SEQUENCE_NAMES"]
sf = P.results / "vcmrs_smoke.json"; smoke = json.loads(sf.read_text()) if sf.exists() else {}
rows = []
for lvl in list(VC["LEVELS"]) + list(VC["COMBINED_LEVELS"]):
    if smoke.get(lvl, {}).get("ok"): rows.append((lvl, "validé", smoke[lvl].get("psnr_y_db"), "déjà fait")); continue
    q, seq = VC["QUALITIES"][-1], sel[0]
    fails = R.run_vcmrs(cfg, ff, root, py, lvl, [q], [seq], ch, None, None, VC["TIMEOUT_S"], VC["ALLOW_RESIZE"], stop_on_error=True)
    ok, psnr, why = not fails, None, (T.diagnose_error(fails[0][1])[:1] if fails else [])
    if ok:
        codec = R.vcmrs_codec(lvl, [q]); rid = L.run_id(seq, codec, q, cfg)
        refs = sorted((P.work / seq / "ref_frames").glob("ref_*.png")); decs = sorted((P.decoded / rid).glob("dec_*.png"))
        qs = [x[0] for x in (L.frame_quality(a, b) for a, b in zip(refs, decs)) if x[0] is not None] if refs and len(refs) == len(decs) else []
        psnr = float(np.mean(qs)) if qs else None; ok = psnr is not None and psnr >= VC["MIN_PSNR_DB"]; why = [] if ok else [f"PSNR_Y {psnr} dB < seuil {VC['MIN_PSNR_DB']} dB"]
    smoke[lvl] = {"ok": ok, "failure": fails[0][1][-1500:] if fails else None, "hints": why, "psnr_y_db": psnr, "quality": q, "sequence": seq}
    rows.append((lvl, "validé" if ok else "écarté", psnr, (why or [""])[0][:90])); sf.write_text(json.dumps(smoke, indent=2, ensure_ascii=False))
sf.write_text(json.dumps(smoke, indent=2, ensure_ascii=False))
print(pd.DataFrame(rows, columns=["configuration", "décision", "PSNR_Y (dB)", "remarque"]).to_string(index=False))
print("Niveaux retenus :", [l for l, d in smoke.items() if d.get("ok")]); save_checkpoint()
''')

# ═════════════════════════════════════════════ 10
md("## 10. Campagne VCM-RS (**autorisation `campaign_vcmrs` requise**) — niveaux validés par le test de fumée, énergie par composant, répétitions")
code(HDR_VC.replace('need("vcmrs_setup")', 'need("campaign_vcmrs")') + r'''
smoke = json.loads((P.results / "vcmrs_smoke.json").read_text()); levels = [l for l in list(VC["LEVELS"]) + list(VC["COMBINED_LEVELS"]) if smoke.get(l, {}).get("ok")]
print("Niveaux :", levels); chf = P.results / "vcmrs_choices.json"
for lvl in levels:
    cli("vcmrs", "--root", root, "--python", py, "--level", lvl, "--choices", chf, "--continue-on-error", check=False); save_checkpoint()
for lvl in levels:
    cli("vcmrs-repeat", "--root", root, "--python", py, "--level", lvl, "--quality", VC["QUALITIES"][-1], "--choices", chf, check=False); save_checkpoint()
''')
code(r'''
cli("reference"); cli("detect"); cli("quality"); save_checkpoint()      # détection des reconstructions VCM-RS (les configurations déjà détectées sont ignorées)
''')


md("""
## 11a. Contrôle croisé « CodeCarbon corrigé » (V10, **autorisation `codecarbon_check` requise**, ≈ 5 min, Colab gratuit)
**But.** Répondre honnêtement à : « que donne CodeCarbon quand on le configure correctement ? » Trois corrections par rapport à V7 : **repos par état** (le GPU au repos est mesuré dans le même état que pendant l'encodage), **fenêtres longues** (≥ 20 s), **puissance CPU imposée** (CodeCarbon ne peut pas lire RAPL sous Colab : on lui impose W/cœur × nombre de threads).
**Ce que ce contrôle PEUT dire** : (C1) si le GPU net de CodeCarbon et le nôtre s'accordent (les deux lisent NVML) ; (C2) si les fenêtres sont assez longues ; (C3) si CodeCarbon ne donne plus de CPU nul (défaut de V7).
**Ce qu'il NE PEUT PAS dire** : avec une puissance imposée, l'énergie CPU de CodeCarbon est « puissance imposée × durée », donc **ESTIMÉE** ; le rapport avec notre modèle reflète surtout le taux d'occupation des cœurs. Il ne remplace aucune mesure et ne modifie aucun résultat principal.
""")
code(r'''
cli("ccheck-cost")   # chiffrage affiché AVANT toute autorisation
''')
code(r'''
# Cette cellule ne doit JAMAIS arrêter « Exécuter tout » : refus d'autorisation, paquet indisponible ou erreur => message, puis on continue.
try:
    if (RUN_ROOT / "results" / "codecarbon_check.json").exists(): print("Contrôle CodeCarbon déjà fait : résultat conservé (results/codecarbon_check.json).")
    elif not AUTH.get("codecarbon_check"): print("Contrôle CodeCarbon NON autorisé (CODECARBON_CHECK = False, cellule 3) : ignoré. Résultats principaux non concernés.")
    else:
        import importlib.util
        if importlib.util.find_spec("codecarbon") is None:
            subprocess.check_call([sys.executable, "-m", "pip", "-q", "install", "codecarbon"]); print("codecarbon installé")
        assert "torch" not in sys.modules, "torch ne doit pas être importé dans ce noyau"
        rc = cli("ccheck", check=False)
        if rc != 0: print("⛔ Contrôle non terminé (code", rc, ") : lire le message ; rien d'autre n'est affecté.")
except Exception as e:
    print("Contrôle CodeCarbon abandonné (", repr(e)[:200], ") : sans conséquence sur les résultats principaux.")
''')

code(r'''
_p = RUN_ROOT / "results" / "codecarbon_check.json"
if _p.exists():
    _j = json.loads(_p.read_text(encoding="utf-8")); print("Statut :", _j.get("statut", _j.get("verdict")))
    if "verdicts" in _j:
        print("Critères écrits avant calcul :"); [print("  ", k, ":", v) for k, v in _j["criteres_ecrits_avant_calcul"].items()]
        print("Verdicts (mécaniques) :", _j["verdicts"]); print("\nLecture :", _j["lecture"])
    _c = RUN_ROOT / "results" / "codecarbon_check.csv"
    if _c.exists(): display_df = pd.read_csv(_c); print(); print(display_df.round(3).to_string(index=False))
else: print("(pas encore de résultat : autorisation non donnée ou contrôle non exécuté)")
''')

# ═════════════════════════════════════════════ 11
md("## 11. Consolidation, validation, analyse, figures, traçabilité")
code(r'''
cli("consolidate")
cli("validate", "--pycoco-sequence", json.loads(Path(os.environ["ECOVCM8_CONFIG"]).read_text())["SEQUENCE_NAMES"][0], )
''')
md("""
### 11b. Analyse complète (iso-débit, iso-précision, BD-rate, inversions de gagnant avec sensibilité CPU ×0,5/×1,5, Pareto) + décision sur H
La décision sur H est calculée **mécaniquement** avec la règle écrite avant calcul (`results/decision_H.json`). Elle ne dit pas pourquoi il y a inversion : voir l'avertissement affiché.
""")
code(r'''
cli("analyze"); cli("summary")
R = RUN_ROOT / "results"
def show(f, n=40, title=None):
    p = R / f
    print("\n━━", title or f, "━━"); print(pd.read_csv(p).round(4).head(n).to_string(index=False) if p.exists() else f"(absent : {f})")
show("b1_check.csv", title="B1 — puissance GPU nette des encodeurs CPU (seuil 2 W)")
show("determinism.csv", title="Déterminisme des flux"); show("window_quality.csv", title="Qualité des fenêtres de mesure (part ≥ critère)")
show("pairwise_summary.csv", 60, "Différences appariées à iso-débit (b − a), IC95 % bootstrap sur les séquences")
show("iso_precision_status.csv", title="Iso-précision : cibles atteignables / inatteignables"); show("bd_rate.csv", 60, "BD-rate (NaN = non applicable, avec raison)")
show("winner_flips_summary.csv", 40, "Inversions de gagnant (dont sensibilité CPU : suffixes _lo = ×0,5, _hi = ×1,5)")
show("preference_conditions.csv", 60, "TABLEAU DES CONDITIONS DE PRÉFÉRENCE (consigne S6) : par séquence et point de fonctionnement, codec préférable selon le débit puis selon chaque coût (énergie ESTIMÉE) ; contenu = descripteurs, sans causalité")
show("pareto_ap_rate_time_energy.csv", 40, "Pareto à 4 objectifs (précision, débit, temps, énergie ESTIMÉE) : part des séquences où la configuration est non dominée")
dh = json.loads((R / "decision_H.json").read_text()) if (R / "decision_H.json").exists() else None
if dh:
    print("\n━━ DÉCISION SUR H (règle écrite avant calcul) ━━")
    for k, v in dh["par_definition"].items(): print(f"  {k}: {v['verdict_H']}  (séquences : {v['n_sequences']}, cellules : {v['n_cellules']})")
    print("\n  ⚠", dh["avertissement"])
''')
md("### 11c. Figures de l'article (affichées ici ; chaque figure a son CSV dans `results/figures/`)")
code(r'''
cli("figures")
from IPython.display import display, Image, Markdown
figdir = RUN_ROOT / "figures"
if not figdir.exists(): figdir = RUN_ROOT / "results" / "figures"
legend = {"F1": "AP50 en fonction du débit (une courbe par codec)", "F2": "rétention d'AP en fonction de l'énergie totale (ESTIMÉE)", "F3": "rétention d'AP en fonction du temps total",
          "F4": "inversions de gagnant (part de cellules, IC95 %)", "F5": "temps par étape (encodage / décodage / détection)",
          "F6": "qualité visuelle (PSNR-Y, SSIM-Y) en fonction du débit — complément", "F7": "rétention d'AP en fonction de l'énergie d'ENCODAGE (ESTIMÉE)", "F8": "frontières de Pareto : non-dominance précision–débit vs précision–débit–temps–énergie"}
for f in sorted(figdir.glob("F*.png")):
    display(Markdown(f"**{f.stem}** — {legend.get(f.stem[:2], '')}  \n_données tracées : `{f.with_suffix('.csv').name}`_")); display(Image(filename=str(f)))
''')
md("""
### 11e. Comparaison descriptive avec V9 (jeu 1 : val, 7 séquences, déjà vues) — **sans seuil, sans fusion**
Lit les résultats V9 sur Drive s'ils existent (`EcoVCM_V9_resultats_A.zip`) et affiche côte à côte la décision sur H et les inversions de gagnant. Rien n'est recalculé ; rien n'est fusionné (grilles différentes).
""")
code(r'''
try:
    _z = DRIVE_ROOT / "EcoVCM_V9_resultats_A.zip"
    if not _z.exists(): print("Résultats V9 absents de Drive (", _z.name, ") : comparaison non faite.")
    else:
        import io as _io
        with zipfile.ZipFile(_z) as zf:
            names = set(zf.namelist()); get = lambda n: zf.read(n)
            v9H = json.loads(get("decision_H.json")) if "decision_H.json" in names else None
            v9F = pd.read_csv(_io.BytesIO(get("winner_flips_summary.csv"))) if "winner_flips_summary.csv" in names else None
        t10H = json.loads((RUN_ROOT / "results" / "decision_H.json").read_text()) if (RUN_ROOT / "results" / "decision_H.json").exists() else None
        for lab, d in (("V9 (val, 7 séquences — vues)", v9H), ("T12 (train, 10 séquences, détecteur VisDrone)", t10H)):
            print("\n━━ Décision sur H :", lab)
            if d: [print(f"  {k}: {v['verdict_H']}  (séquences : {v['n_sequences']}, cellules : {v['n_cellules']})") for k, v in d["par_definition"].items()]
            else: print("  (absente)")
        t10F = pd.read_csv(RUN_ROOT / "results" / "winner_flips_summary.csv") if (RUN_ROOT / "results" / "winner_flips_summary.csv").exists() else None
        for lab, f in (("V9", v9F), ("T12", t10F)):
            print("\n━━ Inversions de gagnant :", lab); print(f.round(3).to_string(index=False) if f is not None else "  (absent)")
except Exception as e:
    print("Comparaison V9 impossible (", repr(e)[:200], ") : sans conséquence sur les résultats T10.")
''')
md("### 11d. Traçabilité, sauvegarde finale et libération de la session")
code(r'''
rt = RUN_ROOT / "results" / "vcmrs_root.txt"
cli("provenance", *(["--vcmrs-root", rt.read_text()] if rt.exists() else []))
save_checkpoint()
res_zip = shutil.make_archive(str(DRIVE_ROOT / f"EcoVCM_V12_resultats_{RUN_TAG}"), "zip", RUN_ROOT / "results"); print("Résultats archivés :", res_zip)
fd = RUN_ROOT / "figures" if (RUN_ROOT / "figures").exists() else RUN_ROOT / "results" / "figures"
if fd.exists(): shutil.copytree(fd, DRIVE_ROOT / f"figures_V12_{RUN_TAG}", dirs_exist_ok=True); print("Figures copiées sur Drive :", DRIVE_ROOT / f"figures_V12_{RUN_TAG}")
shutil.copy2(RUN_ROOT / "results" / "synthese_resultats.md", DRIVE_ROOT / f"synthese_resultats_V12_{RUN_TAG}.md") if (RUN_ROOT / "results" / "synthese_resultats.md").exists() else None
cli("status")
print("\nStatuts : tout ce qui n'a pas été relu par le groupe reste « CORRIGÉ ET TESTÉ en local » ou « NON VÉRIFIÉ » : voir docs/PREREGISTRATION_V8.md §8. Jamais « 100 % ».")
''')
code(r'''
# Libération de la session Colab (dernière cellule). Elle ne s'exécute QUE si tout est sauvegardé sur Drive.
needed = [DRIVE_ROOT / f"EcoVCM_V12_resultats_{RUN_TAG}.zip", CHECKPOINT]
missing = [str(p) for p in needed if not p.exists()]
if missing:
    print("⛔ Session NON libérée : fichiers de sauvegarde absents sur Drive :", missing)
elif not RELEASE_SESSION:
    print("RELEASE_SESSION = False : session conservée (pensez à la libérer : Exécution → Gérer les sessions).")
else:
    print("✔ Sauvegardes présentes sur Drive :", [p.name for p in needed], "\nLibération de la session dans 10 s…")
    time.sleep(10)
    try:
        from google.colab import runtime; runtime.unassign()
    except Exception as e:
        print("Libération automatique impossible (", repr(e)[:120], ") : faire Exécution → Se déconnecter et supprimer l'environnement d'exécution.")
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"},
                                   "colab": {"provenance": [], "gpuType": "T4"}, "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
out = HERE / "EcoVCM_Bench_v12.ipynb"; out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("écrit :", out, "|", len(cells), "cellules")
