"""ecovcm8_lib.py — fonctions d'EcoVCM-Bench V8 (VisDrone-VID, Google Colab / Linux, GPU NVIDIA).
Dérivé de ecovcm_lib.py (V7, conservé tel quel dans legacy_v7/) par tools/make_lib_v8.py : voir docs/V7_to_V8_lib.diff.
Différences : (1) empreinte de PROTOCOLE séparée de la grille de codecs ; (2) identifiant de configuration avec preset ;
(3) temps CPU des processus enfants lu par getrusage (exact) ; (4) matériel Linux ; (5) outils V8 en fin de fichier.
Ce fichier est écrit par le notebook ; les cellules suivantes l'importent et relisent la configuration depuis le disque."""
import os, sys, re, json, gc, time, shutil, subprocess, threading, hashlib, glob, platform, tempfile, math
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
import numpy as np

CONFIG_FILE = Path(os.environ.get("ECOVCM8_CONFIG") or (Path.cwd() / "ecovcm8_config.json"))
VISDRONE_CLASSES = {0: "ignored regions", 1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
                    6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor", 11: "others"}
# Correspondances de classes (mode « coco » = poids COCO ; mode « visdrone10 » = poids entraînés sur VisDrone)
GT_MAP = {"coco": {1: "person", 2: "person", 3: "bicycle", 4: "car", 6: "truck", 9: "bus", 10: "motorcycle"},
          "visdrone10": {k: VISDRONE_CLASSES[k] for k in range(1, 11)}}
PRED_MAP = {"coco": {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"},
            "visdrone10": {i: VISDRONE_CLASSES[i + 1] for i in range(10)}}
# V12 : détecteur entraîné sur VisDrone (10 classes : pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor) ÉVALUÉ sur les
# MÊMES 6 étiquettes que l'article (person, bicycle, car, truck, bus, motorcycle) : pedestrian + people -> person ; van, tricycle, awning-tricycle ne sont pas
# évalués (leur vérité terrain devient une région ignorée, comme en COCO). L'AP50 reste donc comparable à celui de T10.
GT_MAP["visdrone6"] = dict(GT_MAP["coco"])
PRED_MAP["visdrone6"] = {0: "person", 1: "person", 2: "bicycle", 3: "car", 5: "truck", 8: "bus", 9: "motorcycle"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()

# ───────────────────────── configuration et chemins
def save_cfg(cfg):
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

def load_cfg():
    if not CONFIG_FILE.exists():
        raise FileNotFoundError("ecovcm8_config.json introuvable : exécuter d'abord la cellule de configuration (section 2).")
    return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))

def paths(cfg):
    root = Path(cfg["PROJECT_DIR"])
    p = SimpleNamespace(project=root, work=root / "work", bitstreams=root / "bitstreams", decoded=root / "decoded",
                        results=root / "results", figures=root / "results" / "figures",
                        detections=root / "results" / "detections", gt=root / "gt", manifest=root / "manifest",
                        models=root / "models")
    for v in vars(p).values():
        v.mkdir(parents=True, exist_ok=True)
    return p

PROTOCOL_KEYS = ["FRAMES_PER_SEQ", "FRAME_STEP", "START_OFFSET", "MAX_SIDE", "FPS", "GOP_SIZE", "THREADS"]

def exp_hash(cfg):
    """V8 : empreinte du PROTOCOLE seul (fenêtre d'images, résolution, fps, GOP, threads). La grille de codecs (CRF, QP, presets)
    n'en fait plus partie : ajouter un point ne change pas l'empreinte, donc les résultats déjà calculés restent valides et réutilisés.
    Le nom exp_hash est conservé pour limiter les écarts avec V7."""
    blob = json.dumps({k: cfg.get(k) for k in PROTOCOL_KEYS}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]

def legacy_v7_hash(cfg):
    """Formule exacte de l'empreinte V7 (protocole + grille de codecs) : sert uniquement à reconnaître les lignes V7 (ex. 383c0e54)."""
    blob = json.dumps({k: cfg.get(k) for k in PROTOCOL_KEYS} | {"codecs": cfg["CODECS"]}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:8]

def append_jsonl(path, rec):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")

def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out

def done_keys(path, **match):
    return {r["key"] for r in read_jsonl(path) if all(r.get(k) == v for k, v in match.items())}

# ───────────────────────── mémoire et ressources
def memory_status():
    import psutil
    vm = psutil.virtual_memory()
    me = psutil.Process()
    rss = me.memory_info().rss
    for c in me.children(recursive=True):
        try:
            rss += c.memory_info().rss
        except Exception:
            pass
    return {"total_gb": vm.total / 1024**3, "available_gb": vm.available / 1024**3, "process_rss_gb": rss / 1024**3}

def check_memory(cfg, where=""):
    """Libère la mémoire puis vérifie le budget. Lève MemoryError si le budget dur est dépassé."""
    gc.collect()
    s = memory_status()
    msg = f"[RAM {where}] process {s['process_rss_gb']:.2f} Go | disponible {s['available_gb']:.2f} Go"
    if s["process_rss_gb"] > cfg["RAM_HARD_LIMIT_GB"]:
        raise MemoryError(msg + f" > limite dure {cfg['RAM_HARD_LIMIT_GB']} Go")
    if s["available_gb"] < cfg["MIN_AVAILABLE_GB"]:
        raise MemoryError(msg + f" : moins de {cfg['MIN_AVAILABLE_GB']} Go disponibles. Fermer des applications puis relancer (la reprise est automatique).")
    if s["process_rss_gb"] > cfg["RAM_BUDGET_GB"]:
        print("ATTENTION", msg, f"> budget cible {cfg['RAM_BUDGET_GB']} Go")
    return s

class InProcMonitor:
    """Mesure CPU (temps CPU / durée) et pic de RAM du processus courant pendant un bloc de code."""
    def __init__(self, poll=0.05):
        self.poll, self.result = poll, {}
    def __enter__(self):
        import psutil
        self.p = psutil.Process()
        ct = self.p.cpu_times(); self.cpu0 = ct.user + ct.system
        self.peak = self.p.memory_info().rss; self._stop = threading.Event()
        def loop():
            while not self._stop.is_set():
                try:
                    self.peak = max(self.peak, self.p.memory_info().rss)
                except Exception:
                    pass
                time.sleep(self.poll)
        self._t = threading.Thread(target=loop, daemon=True); self._t.start()
        self.t0 = time.perf_counter()
        return self
    def __exit__(self, *a):
        wall = time.perf_counter() - self.t0
        self._stop.set(); self._t.join()
        ct = self.p.cpu_times(); cpu = ct.user + ct.system - self.cpu0
        n = os.cpu_count() or 1
        self.result = {"wall_s": wall, "cpu_s": cpu, "cpu_cores_avg": cpu / wall if wall else None,
                       "cpu_util_pct": 100 * cpu / (wall * n) if wall else None, "peak_rss_mb": self.peak / 1024**2}

def run_monitored(cmd, poll=0.02, timeout=900, cwd=None, env=None, stdout_file=None, tail=1500):
    """Lance une commande externe (ffmpeg) et mesure durée, temps CPU et pic de RAM de l'arbre de processus."""
    import psutil
    errf = tempfile.TemporaryFile()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        import resource as _resource; _ru0 = _resource.getrusage(_resource.RUSAGE_CHILDREN)
    except Exception:
        _resource = None; _ru0 = None
    t0 = time.perf_counter()
    outf = open(stdout_file, "wb") if stdout_file else None
    p = subprocess.Popen([str(c) for c in cmd], stdout=outf if outf else subprocess.DEVNULL, stderr=errf, creationflags=flags,
                         cwd=str(cwd) if cwd else None, env=env)
    ps = psutil.Process(p.pid)
    cpu, peak = {}, 0
    while True:
        try:
            p.wait(timeout=poll)
            break
        except subprocess.TimeoutExpired:
            if time.perf_counter() - t0 > timeout:
                p.kill(); p.wait(); break
            rss = 0
            try:
                for q in [ps] + ps.children(recursive=True):
                    try:
                        rss += q.memory_info().rss
                        ct = q.cpu_times(); cpu[q.pid] = max(cpu.get(q.pid, 0.0), ct.user + ct.system)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except psutil.NoSuchProcess:
                pass
            peak = max(peak, rss)
    wall = time.perf_counter() - t0
    errf.seek(0); err = errf.read().decode("utf-8", errors="replace")[-tail:]; errf.close()
    if outf: outf.close()
    cpu_poll = sum(cpu.values()); n = os.cpu_count() or 1
    cpu_s = cpu_poll
    if _ru0 is not None:                      # V8 : temps CPU exact des enfants terminés (user + system), Linux
        _ru1 = _resource.getrusage(_resource.RUSAGE_CHILDREN); cpu_s = (_ru1.ru_utime - _ru0.ru_utime) + (_ru1.ru_stime - _ru0.ru_stime)
    return {"returncode": p.returncode, "wall_s": wall, "cpu_s": cpu_s, "cpu_s_polled": cpu_poll,
            "cpu_cores_avg": cpu_s / wall if wall else None, "cpu_util_pct": 100 * cpu_s / (wall * n) if wall else None,
            "peak_rss_mb": peak / 1024**2, "stderr": err}

def run_simple(cmd, timeout=120):
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        p = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout, creationflags=flags)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError:
        return 127, "", "commande introuvable"
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"

# ───────────────────────── FFmpeg
def setup_ffmpeg(cfg, verbose=False):
    """Localise ffmpeg/ffprobe (chemin manuel → PATH → dossier WinGet), ajoute leur dossier au PATH du kernel."""
    ff, fp = cfg.get("FFMPEG_EXE"), cfg.get("FFPROBE_EXE")
    cand_dirs = []
    if cfg.get("FFMPEG_BIN"):
        cand_dirs.append(Path(cfg["FFMPEG_BIN"]))
    ff = ff or shutil.which("ffmpeg"); fp = fp or shutil.which("ffprobe")
    if not ff or not fp:
        local = os.environ.get("LOCALAPPDATA", "")
        for pat in (os.path.join(local, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "ffmpeg-*", "bin"),
                    r"C:\ffmpeg\bin", r"C:\Program Files\ffmpeg\bin"):
            cand_dirs += [Path(x) for x in glob.glob(pat)]
        for d in cand_dirs:
            ff = ff or (str(d / "ffmpeg.exe") if (d / "ffmpeg.exe").exists() else None)
            fp = fp or (str(d / "ffprobe.exe") if (d / "ffprobe.exe").exists() else None)
    if not ff or not fp:
        raise RuntimeError("ffmpeg/ffprobe introuvables. Renseigner FFMPEG_EXE et FFPROBE_EXE (chemins complets .exe) "
                           "dans la cellule de configuration (section 2). Commande utile : where ffmpeg")
    for exe in (ff, fp):
        d = str(Path(exe).parent)
        if d not in os.environ["PATH"].split(os.pathsep):
            os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]
    rc, out, _ = run_simple([ff, "-version"])
    info = {"ffmpeg": str(ff), "ffprobe": str(fp), "version": out.splitlines()[0] if out else None}
    return info

def ffmpeg_codecs(ffmpeg):
    def parse(kind):
        _, out, _ = run_simple([ffmpeg, "-hide_banner", kind])
        names = set()
        for line in out.splitlines():
            m = re.match(r"^\s*[VAS][A-Z.]{5}\s+(\S+)", line)
            if m:
                names.add(m.group(1))
        return names
    return parse("-encoders"), parse("-decoders")

# ───────────────────────── VisDrone
VID_COLS = ["frame", "track_id", "x", "y", "w", "h", "flag", "category", "truncation", "occlusion"]

def find_visdrone_splits(root):
    root = Path(root)
    out = []
    for seq_dir in root.rglob("sequences"):
        ann_dir = seq_dir.parent / "annotations"
        if seq_dir.is_dir() and ann_dir.is_dir():
            out.append({"split": seq_dir.parent.name, "sequences_dir": seq_dir, "annotations_dir": ann_dir})
    return sorted(out, key=lambda d: d["split"])

def list_sequences(root, split_filter=None):
    seqs = []
    all_splits = find_visdrone_splits(root)
    exact = bool(split_filter) and any(s["split"] == split_filter for s in all_splits)   # nom de dossier exact prioritaire ; sinon sous-chaîne (« val » → VisDrone2019-VID-val)
    for s in all_splits:
        if split_filter and (s["split"] != split_filter if exact else split_filter not in s["split"]):
            continue
        for d in sorted(p for p in s["sequences_dir"].iterdir() if p.is_dir()):
            ann = s["annotations_dir"] / (d.name + ".txt")
            seqs.append({"split": s["split"], "name": d.name, "dir": d, "ann_file": ann if ann.exists() else None})
    return seqs

def read_annotations(path):
    import pandas as pd
    df = pd.read_csv(path, header=None, usecols=range(10), names=VID_COLS)
    return df

def image_files(seq_dir):
    files = [p for p in Path(seq_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp")]
    return sorted(files, key=lambda p: (int(p.stem) if p.stem.isdigit() else 10**9, p.name))

def frame_id(p):
    return int(Path(p).stem) if Path(p).stem.isdigit() else None

def select_window(files, cfg):
    start, step, n = cfg["START_OFFSET"], cfg["FRAME_STEP"], cfg["FRAMES_PER_SEQ"]
    return files[start: start + n * step: step][:n]

def sequence_profile(seq, cfg):
    """Statistiques d'une séquence sur la fenêtre de frames retenue (aide au choix de séquences contrastées)."""
    from PIL import Image
    files = image_files(seq["dir"])
    win = select_window(files, cfg)
    row = {"split": seq["split"], "name": seq["name"], "n_frames_total": len(files), "n_frames_window": len(win),
           "has_annotation": seq["ann_file"] is not None, "boxes_per_frame": 0.0, "median_box_px": None}
    if files:
        with Image.open(files[0]) as im:
            row["width"], row["height"] = im.size
    if seq["ann_file"] is not None and win:
        ann = read_annotations(seq["ann_file"])
        ids = {frame_id(p) for p in win}
        a = ann[ann.frame.isin(ids)]
        valid = a[(a.flag == 1) & a.category.between(1, 10)]
        row["boxes_per_frame"] = round(len(valid) / max(1, len(win)), 1)
        row["median_box_px"] = float(np.sqrt((valid.w * valid.h)).median()) if len(valid) else None
        row["annotated_frame_ids_ok"] = bool(ids <= set(ann.frame.unique()) | set())  # ids présents dans l'annotation
        row["ann_frame_range"] = f"{ann.frame.min()}–{ann.frame.max()}"
    return row

def pick_sequences(profiles, cfg):
    names = cfg.get("SEQUENCE_NAMES")
    if names:
        missing = [n for n in names if n not in set(profiles.name)]
        if missing:
            raise ValueError(f"Séquences introuvables : {missing}")
        return list(names)
    need = cfg["FRAMES_PER_SEQ"]
    ok = profiles[(profiles.has_annotation) & (profiles.n_frames_window >= need) & (profiles.boxes_per_frame > 0)]
    ok = ok.sort_values("boxes_per_frame")
    n = min(cfg["N_SEQUENCES"], len(ok))
    if n == 0:
        raise RuntimeError("Aucune séquence exploitable (annotations ou nombre de frames insuffisants).")
    idx = np.unique(np.linspace(0, len(ok) - 1, n).round().astype(int))   # densités faible → forte
    return list(ok.iloc[idx].name)

def prepare_sequence(cfg, seq, force=False):
    """Écrit les frames de travail (redimensionnées, dimensions paires), le manifeste, les annotations
    originales sélectionnées et la vérité terrain mise à l'échelle. Traitement image par image."""
    import cv2, pandas as pd
    p = paths(cfg); h = exp_hash(cfg)
    wdir = p.work / seq["name"] / "frames"; marker = p.work / seq["name"] / "prepared.json"
    if marker.exists() and not force and json.loads(marker.read_text())["exp_hash"] == h:
        return pd.read_csv(p.manifest / f"{seq['name']}_frames.csv")
    shutil.rmtree(p.work / seq["name"], ignore_errors=True); wdir.mkdir(parents=True, exist_ok=True)
    files = select_window(image_files(seq["dir"]), cfg)
    ann = read_annotations(seq["ann_file"])
    recs, gt, ann_rows = [], {}, []
    for k, src in enumerate(files, start=1):
        im = cv2.imread(str(src))
        if im is None:
            raise RuntimeError(f"Image illisible : {src}")
        H, W = im.shape[:2]
        sc = min(1.0, cfg["MAX_SIDE"] / max(H, W))
        nw, nh = int(round(W * sc)), int(round(H * sc)); nw -= nw % 2; nh -= nh % 2
        if (nw, nh) != (W, H):
            im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        dst = wdir / f"frame_{k:05d}.png"
        cv2.imwrite(str(dst), im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        fid = frame_id(src); sx, sy = nw / W, nh / H
        rows = ann[ann.frame == fid]
        gt[str(fid)] = [[int(r.category), int(r.flag), r.x * sx, r.y * sy, (r.x + r.w) * sx, (r.y + r.h) * sy,
                         int(r.truncation), int(r.occlusion)] for r in rows.itertuples(index=False)]
        for r in rows.itertuples(index=False):
            ann_rows.append({**r._asdict(), "seq": seq["name"], "scale_x": sx, "scale_y": sy})
        recs.append({"sequence": seq["name"], "split": seq["split"], "order": k, "frame_id": fid, "src_path": str(src),
                     "work_path": str(dst), "orig_w": W, "orig_h": H, "width": nw, "height": nh, "scale_x": sx, "scale_y": sy,
                     "n_annotation_rows": len(rows)})
        del im
    df = pd.DataFrame(recs)
    df.to_csv(p.manifest / f"{seq['name']}_frames.csv", index=False)
    pd.DataFrame(ann_rows).to_csv(p.manifest / f"{seq['name']}_annotations_original.csv", index=False)
    (p.gt / f"{seq['name']}.json").write_text(json.dumps(gt))
    marker.write_text(json.dumps({"exp_hash": h, "n_frames": len(df), "prepared_utc": utc_now()}))
    gc.collect()
    return df

def load_gt(cfg, seq_name):
    raw = json.loads((paths(cfg).gt / f"{seq_name}.json").read_text())
    return {int(k): v for k, v in raw.items()}

# ───────────────────────── source vidéo, encodage, décodage
def ffprobe_nframes(ffprobe, path, fmt=None):
    cmd = [ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames",
           "-of", "csv=p=0"]
    if fmt:
        cmd += ["-f", fmt]
    rc, out, err = run_simple(cmd + [str(path)], timeout=180)
    try:
        return int(out.strip().splitlines()[0].strip(","))
    except Exception:
        return None

def create_source(cfg, ff, seq_name, force=False):
    """Source de référence commune à tous les encodeurs : Y4M non compressé en yuv420p + frames de référence (RGB)."""
    p = paths(cfg); wd = p.work / seq_name
    src = wd / "source.y4m"; ref = wd / "ref_frames"
    n_expected = len(list((wd / "frames").glob("frame_*.png")))
    if src.exists() and ref.exists() and len(list(ref.glob("ref_*.png"))) == n_expected and not force:
        return src, ref
    shutil.rmtree(ref, ignore_errors=True); ref.mkdir(parents=True)
    cmd = [ff["ffmpeg"], "-hide_banner", "-loglevel", "error", "-y", "-framerate", str(cfg["FPS"]),
           "-i", str(wd / "frames" / "frame_%05d.png"), "-an", "-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe", str(src)]
    rc, _, err = run_simple(cmd, timeout=600)
    if rc != 0:
        raise RuntimeError("Création de la source impossible : " + err)
    cmd = [ff["ffmpeg"], "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-an", "-fps_mode", "passthrough",
           "-pix_fmt", "rgb24", str(ref / "ref_%05d.png")]
    rc, _, err = run_simple(cmd, timeout=600)
    if rc != 0:
        raise RuntimeError("Extraction des frames de référence impossible : " + err)
    if len(list(ref.glob("ref_*.png"))) != n_expected:
        raise RuntimeError(f"Nombre de frames de référence incohérent pour {seq_name}")
    return src, ref

STREAM_FORMAT = {"libx264": "h264", "libx265": "hevc", "libvvenc": "vvc", "libsvtav1": "ivf", "libaom-av1": "ivf", "libvpx-vp9": "ivf"}
RAW_ELEMENTARY = ("h264", "hevc", "vvc")   # seuls ces demuxers acceptent -framerate ; ivf/matroska portent déjà les horodatages

def build_encode_cmd(cfg, ff, codec, value, src, out):
    enc = codec["encoder"]; T = str(cfg["THREADS"])
    cmd = [ff["ffmpeg"], "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-an", "-c:v", enc,
           "-pix_fmt", "yuv420p", "-threads", T]
    if codec.get("preset") is not None:
        cmd += ["-preset", str(codec["preset"])]
    cmd += [f"-{codec['param']}", str(value)]
    if cfg.get("GOP_SIZE"):
        cmd += ["-g", str(cfg["GOP_SIZE"])]
    if enc == "libx265":
        cmd += ["-x265-params", f"log-level=error:pools={T}:frame-threads={T}"]
    cmd += list(codec.get("extra", []))
    cmd += ["-f", codec.get("stream_format", STREAM_FORMAT.get(enc, "matroska")), str(out)]
    return cmd

def build_decode_cmd(cfg, ff, codec, bitstream, out_pattern=None):
    fmt = codec.get("stream_format", STREAM_FORMAT.get(codec["encoder"], "matroska"))
    cmd = [ff["ffmpeg"], "-hide_banner", "-loglevel", "error", "-y", "-threads", str(cfg["THREADS"]),
           *(["-framerate", str(cfg["FPS"])] if fmt in RAW_ELEMENTARY else []), "-f", fmt, "-i", str(bitstream), "-an", "-fps_mode", "passthrough"]
    if out_pattern is None:
        return cmd + ["-f", "null", "-"]
    return cmd + ["-pix_fmt", "rgb24", str(out_pattern)]

def config_id(seq, codec, value):
    """Identifiant d'une CONFIGURATION (séquence × encodeur × preset × paramètre), sans la répétition ni l'empreinte."""
    return f"{seq}__{codec['name']}__p{codec.get('preset')}__{codec['param']}{value}"

def run_id(seq, codec, value, cfg):
    """Identifiant d'une configuration dans un protocole donné. Les répétitions ajoutent « |repK » dans la clé (task_key)."""
    return f"{config_id(seq, codec, value)}__{exp_hash(cfg)}"

def task_key(rid, rep):
    return f"{rid}|rep{int(rep)}"

def parse_run_id(rid):
    """seq, codec, preset, param+valeur, empreinte (inverse de run_id)."""
    seq, codec, preset, pv, h = rid.split("__")
    return {"sequence": seq, "codec": codec, "preset": preset[1:], "pv": pv, "exp_hash": h}

# ───────────────────────── détecteur
CANONICAL_WEIGHTS = "/content/ecovcm_run_v8_T10/models/yolov8n.pt"   # chemin de T10 : sert de référence pour que la signature ne dépende pas du nom du dossier du run
def detector_signature(info):
    keys = ["weights", "backend", "device", "imgsz", "conf", "nms_iou", "class_mode", "ultralytics", "openvino"]
    d = {k: info.get(k) for k in keys}
    if str(d.get("weights") or "").replace("\\", "/").endswith("/models/yolov8n.pt"):
        d["weights"] = CANONICAL_WEIGHTS      # même fichier yolov8n.pt, dossier de run différent (T10 → T10X) : signature identique si les paramètres et la version d'Ultralytics sont identiques
    return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]

def load_detector(cfg, verbose=True):
    """Charge YOLO (Ultralytics). Ordre : OpenVINO sur GPU Intel → OpenVINO CPU → PyTorch CPU.
    Le même détecteur est ensuite utilisé pour TOUTES les images (originales, source, reconstructions)."""
    import ultralytics
    from ultralytics import YOLO
    p = paths(cfg)
    model = YOLO(cfg["MODEL_WEIGHTS"])
    info = {"weights": str(cfg["MODEL_WEIGHTS"]), "imgsz": cfg["IMGSZ"], "conf": cfg["CONF"], "nms_iou": cfg["NMS_IOU"],
            "class_mode": cfg["CLASS_MODE"], "ultralytics": ultralytics.__version__, "attempts": []}
    try:      # V12 : empreinte du fichier de poids (provenance du détecteur)
        import hashlib as _hl
        _h = _hl.sha256()
        with open(cfg["MODEL_WEIGHTS"], "rb") as _f:
            for _b in iter(lambda: _f.read(1 << 20), b""): _h.update(_b)
        info["weights_sha256"] = _h.hexdigest()
    except Exception as _e:
        info["weights_sha256"] = f"illisible : {_e!r}"
    try:
        import torch; info["torch"] = torch.__version__
    except Exception:
        info["torch"] = None
    chosen = None
    ov_devices = []
    if cfg["USE_OPENVINO"]:
        try:
            import openvino as ov
            info["openvino"] = ov.__version__
            core = ov.Core(); ov_devices = list(core.available_devices)
            info["openvino_devices"] = {d: core.get_property(d, "FULL_DEVICE_NAME") for d in ov_devices}
        except Exception as e:
            info["attempts"].append(f"openvino indisponible : {e!r}")
    if ov_devices:
        stem = Path(str(cfg["MODEL_WEIGHTS"])).stem
        export_dir = p.models / f"{stem}_openvino_{cfg['IMGSZ']}"
        try:
            if not export_dir.exists():
                out = Path(model.export(format="openvino", imgsz=cfg["IMGSZ"], half=False, dynamic=False, verbose=False))
                shutil.copytree(out, export_dir)
            ov_model = YOLO(str(export_dir), task="detect")
            order = [d for d in cfg["DEVICE_PREFERENCE"] if d in ov_devices and (d != "NPU" or cfg["ALLOW_NPU"])]
            dummy = np.random.default_rng(0).integers(0, 255, (cfg["IMGSZ"], cfg["IMGSZ"], 3), dtype=np.uint8)
            for dev in order:
                try:
                    ov_model.predict(source=dummy, imgsz=cfg["IMGSZ"], conf=cfg["CONF"], device=f"intel:{dev.lower()}", verbose=False)
                    chosen = (ov_model, "openvino", f"intel:{dev.lower()}")
                    info["attempts"].append(f"{dev} : OK")
                    break
                except Exception as e:
                    info["attempts"].append(f"{dev} : échec ({str(e)[:160]})")
        except Exception as e:
            info["attempts"].append(f"export/chargement OpenVINO : échec ({str(e)[:200]})")
    if chosen is None:
        dev = "cpu"
        want = cfg.get("DETECTOR_DEVICE", "auto")
        if want in ("auto", "cuda"):
            try:
                import torch
                if torch.cuda.is_available():
                    dev = "cuda:0"; info["cuda_device"] = torch.cuda.get_device_name(0)
                elif want == "cuda":
                    info["attempts"].append("CUDA demandé mais indisponible : repli CPU")
            except Exception as e:
                info["attempts"].append(f"torch/CUDA : {e!r}")
        chosen = (model, "pytorch", dev)
    det = SimpleNamespace(model=chosen[0], backend=chosen[1], device=chosen[2], cfg=cfg)
    info.update({"backend": det.backend, "device": det.device})
    info["signature"] = detector_signature(info)
    det.info = info
    (p.results / "detector_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return det

def detect_files(det, files):
    """Détection image par image (batch = 1). Retourne (prédictions, durées par image, détail Ultralytics)."""
    cfg = det.cfg
    preds, times, spd = [], [], {"preprocess": 0.0, "inference": 0.0, "postprocess": 0.0}
    for f in files:
        t0 = time.perf_counter()
        r = det.model.predict(source=str(f), imgsz=cfg["IMGSZ"], conf=cfg["CONF"], iou=cfg["NMS_IOU"],
                              max_det=cfg["MAX_DET"], device=det.device, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        for k in spd:
            spd[k] += float(r.speed.get(k, 0.0))
        if r.boxes is not None and len(r.boxes):
            xy = r.boxes.xyxy.cpu().numpy(); cf = r.boxes.conf.cpu().numpy(); cl = r.boxes.cls.cpu().numpy().astype(int)
            preds.append([[int(c), float(s), *map(float, b)] for b, s, c in zip(xy, cf, cl)])
        else:
            preds.append([])
        del r
    return preds, times, {k: v / max(1, len(files)) for k, v in spd.items()}


def warmup_detector(cfg, det, n=3):
    """Appels de chauffe HORS mesure (init CUDA, cuDNN, allocations) : évite le 1er appel aberrant (~2 s/image observé)."""
    import cv2
    tmp = Path(tempfile.mkdtemp(prefix="ecovcm_warm_"))
    try:
        w = int(cfg.get("MAX_SIDE", 640)); h = max(2, (w * 9 // 16) // 2 * 2)
        f = tmp / "warm.png"; cv2.imwrite(str(f), np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8))
        out = []
        for _ in range(max(1, n)):
            _, times, _ = detect_files(det, [f]); out.append(float(times[0]))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

# ───────────────────────── évaluation (AP50 / mAP approchés, protocole VisDrone simplifié)
def _iou(a, b):
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9), inter / (aa[:, None] + 1e-9)

def _ap(rec, prec):
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

def gt_to_eval(raw_gt, gt_map):
    """VisDrone brut → (objets évalués par label, régions ignorées). Les catégories sans équivalent (0 = zones ignorées,
    11 = others, classes non mappées) et les boîtes flag=0 deviennent des RÉGIONS IGNORÉES (jamais de faux label)."""
    gt, ign = {}, {}
    for fid, objs in raw_gt.items():
        g, i = [], []
        for cat, flag, x1, y1, x2, y2, *_ in objs:
            if x2 <= x1 or y2 <= y1:
                continue
            if flag == 1 and cat in gt_map:
                g.append((gt_map[cat], [x1, y1, x2, y2]))
            else:
                i.append([x1, y1, x2, y2])
        gt[fid], ign[fid] = g, i
    return gt, ign

def preds_to_eval(preds_by_frame, pred_map, min_score=0.0):
    out = {}
    for fid, ps in preds_by_frame.items():
        out[fid] = [(pred_map[c], s, [x1, y1, x2, y2]) for c, s, x1, y1, x2, y2 in ps if c in pred_map and s >= min_score]
    return out

def evaluate(preds, gt, ign, thresholds, ioa_ignore=0.5):
    """AP par classe (interpolation « all-points »), moyenne sur les classes ayant des GT.
    ap50 = IoU 0,50 ; map = moyenne sur les seuils d'IoU fournis."""
    labels = sorted({l for objs in gt.values() for l, _ in objs})
    if not labels:
        return {"ap50": float("nan"), "map": float("nan"), "n_gt": 0, "n_pred": 0, "labels": [], "ap50_per_class": {}}
    kept = {}
    n_pred = 0
    for fid, ps in preds.items():
        igb = ign.get(fid, [])
        keep = []
        for lab, s, box in ps:
            if igb:
                _, ioa = _iou([box], igb)
                if ioa.max() >= ioa_ignore:
                    continue
            keep.append((lab, s, box))
        kept[fid] = keep; n_pred += len(keep)
    ap_cls = {t: {} for t in thresholds}
    for lab in labels:
        gtb = {fid: np.array([b for l, b in objs if l == lab], float).reshape(-1, 4) for fid, objs in gt.items()}
        n_gt = sum(len(v) for v in gtb.values())
        dets = [(s, fid, box) for fid, ps in kept.items() for l, s, box in ps if l == lab]
        dets.sort(key=lambda d: -d[0])
        ious = []
        for s, fid, box in dets:
            g = gtb.get(fid)
            ious.append(_iou([box], g)[0][0] if g is not None and len(g) else np.zeros(0))
        for t in thresholds:
            used = {fid: np.zeros(len(v), bool) for fid, v in gtb.items()}
            tp = np.zeros(len(dets)); fp = np.zeros(len(dets))
            for k, (s, fid, box) in enumerate(dets):
                iou = ious[k]
                if len(iou) and iou.max() >= t:
                    j = int(iou.argmax())
                    if not used[fid][j]:
                        used[fid][j] = True; tp[k] = 1; continue
                fp[k] = 1
            tpc, fpc = np.cumsum(tp), np.cumsum(fp)
            rec = tpc / max(1, n_gt); prec = tpc / np.maximum(tpc + fpc, 1e-9)
            ap_cls[t][lab] = _ap(rec, prec) if len(dets) else 0.0
    t50 = min(thresholds, key=lambda t: abs(t - 0.5))
    return {"ap50": float(np.mean(list(ap_cls[t50].values()))),
            "map": float(np.mean([np.mean(list(ap_cls[t].values())) for t in thresholds])),
            "n_gt": int(sum(len(v) for v in gt.values())),
            "n_pred": n_pred, "labels": labels, "ap50_per_class": {k: float(v) for k, v in ap_cls[t50].items()}}

# ───────────────────────── qualité visuelle
def frame_quality(ref_png, dec_png):
    import cv2
    a = cv2.imread(str(ref_png)); b = cv2.imread(str(dec_png))
    if a is None or b is None or a.shape != b.shape:
        return None, None
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    mse = float(np.mean((ga.astype(np.float64) - gb.astype(np.float64)) ** 2))
    psnr = 100.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)
    try:
        from skimage.metrics import structural_similarity
        ssim = float(structural_similarity(ga, gb, data_range=255))
    except Exception:
        ssim = None
    return psnr, ssim

# ───────────────────────── consolidation et analyse
# (merge_stages de V7 retiré : voir ecovcm8_analysis.consolidate — répétitions, énergie mesurée / modélisée, empreintes)

def pareto_front(df, maximize, minimize):
    d = df.dropna(subset=list(maximize) + list(minimize)).reset_index(drop=True)
    if d.empty:
        return d
    X = np.column_stack([-d[list(maximize)].values.astype(float), d[list(minimize)].values.astype(float)])
    keep = np.ones(len(d), bool)
    for i in range(len(X)):
        if (np.all(X <= X[i], axis=1) & np.any(X < X[i], axis=1)).any():
            keep[i] = False
    return d[keep]

def matched_bitrate(df, metrics, n_targets=5, ref_codec=None):
    """Valeurs de chaque codec à débits IDENTIQUES (interpolation linéaire en log-débit, plage commune uniquement)."""
    import pandas as pd
    rows, notes = [], []
    for seq, g in df.groupby("sequence"):
        per = {}
        for codec, gc_ in g.groupby("codec"):
            a = gc_.groupby("bitrate_kbps", as_index=False)[metrics].median().sort_values("bitrate_kbps")
            if len(a) >= 2:
                per[codec] = a
        if len(per) < 2:
            notes.append((seq, "moins de 2 codecs avec ≥ 2 points")); continue
        lo = max(a.bitrate_kbps.min() for a in per.values()); hi = min(a.bitrate_kbps.max() for a in per.values())
        if hi <= lo:
            notes.append((seq, "plages de débit non recouvrantes : comparaison à débit proche impossible")); continue
        for tgt in np.geomspace(lo, hi, n_targets):
            for codec, a in per.items():
                r = {"sequence": seq, "target_kbps": float(tgt), "codec": codec}
                for m in metrics:
                    v = a[m].values.astype(float); x = np.log10(a.bitrate_kbps.values)
                    ok = ~np.isnan(v)
                    r[m] = float(np.interp(np.log10(tgt), x[ok], v[ok])) if ok.sum() >= 2 else np.nan
                rows.append(r)
    out = pd.DataFrame(rows)
    if len(out) and ref_codec in set(out.codec):
        ref = out[out.codec == ref_codec].set_index(["sequence", "target_kbps"])
        for m in metrics:
            out[f"delta_{m}_vs_{ref_codec}"] = [getattr(r, m) - ref[m].get((r.sequence, r.target_kbps), np.nan) for r in out.itertuples()]
    return out, notes


# ───────────────────────── compléments : matériel, énergie, détecteur partagé, évaluation d'un run, codecs
def hardware_info(cfg):
    info = {"os": platform.platform(), "python": sys.version.split()[0], "logical_cpus": os.cpu_count()}
    def ps(q):
        rc, out, _ = run_simple(["powershell", "-NoProfile", "-Command", q], timeout=40)
        return [l.strip() for l in out.splitlines() if l.strip()] if rc == 0 else []
    if os.name == "nt":
        info["cpu"] = ps("(Get-CimInstance Win32_Processor).Name")
        info["gpu"] = ps("(Get-CimInstance Win32_VideoController).Name")
    else:
        model = None
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.lower().startswith("model name"):
                    model = line.split(":", 1)[1].strip(); break
        except Exception:
            pass
        info["cpu"] = [model or platform.processor() or platform.machine()]
        rc, o, _ = run_simple(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,pstate", "--format=csv,noheader"], timeout=30)
        info["gpu"] = [l.strip() for l in o.splitlines() if l.strip()] if rc == 0 else []
    m = memory_status()
    info["ram_total_gb"] = round(m["total_gb"], 2); info["ram_available_gb"] = round(m["available_gb"], 2)
    info["disk_free_gb"] = round(shutil.disk_usage(Path(cfg["PROJECT_DIR"]).anchor or ".").free / 1024**3, 1)
    return info

def probe_energy_counters():
    """Sonde INFORMATIVE des compteurs « Energy Meter » de Windows. Aucune conversion en joules n'est faite ici :
    les unités et la fiabilité dépendent du matériel et doivent être validées avec un wattmètre externe."""
    res = {"available": False, "counters": [], "raw_sample": None,
           "note": "Sonde Windows uniquement." if os.name != "nt" else ""}
    if os.name != "nt":
        return res
    rc, out, err = run_simple(["typeperf", "-qx", "Energy Meter"], timeout=40)
    lines = [l.strip().strip('"') for l in out.splitlines() if "Energy Meter" in l]
    res["counters"] = lines[:30]
    power = [l for l in lines if l.lower().endswith("\\power")]
    if power:
        rc, out, err = run_simple(["typeperf", power[0], "-sc", "1"], timeout=40)
        res["raw_sample"] = out.strip()[-400:]
        res["available"] = rc == 0
    else:
        res["note"] = "Aucun compteur « Energy Meter » exposé par ce système : énergie non mesurable par logiciel."
    return res

_DET = {"obj": None, "key": None}
def get_detector(cfg):
    key = json.dumps({k: cfg.get(k) for k in ["MODEL_WEIGHTS", "IMGSZ", "CONF", "NMS_IOU", "CLASS_MODE", "USE_OPENVINO",
                                          "DEVICE_PREFERENCE", "ALLOW_NPU", "MAX_DET", "DETECTOR_DEVICE"]}, sort_keys=True)
    if _DET["obj"] is None or _DET["key"] != key:
        _DET["obj"], _DET["key"] = load_detector(cfg), key
    return _DET["obj"]

def load_manifest(cfg, name):
    import pandas as pd
    return pd.read_csv(paths(cfg).manifest / f"{name}_frames.csv")

def save_detections(cfg, tag, frame_ids, preds):
    (paths(cfg).detections / f"{tag}.json").write_text(json.dumps({"frame_ids": frame_ids, "preds": preds}))

def load_detections(cfg, tag):
    d = json.loads((paths(cfg).detections / f"{tag}.json").read_text())
    return d["frame_ids"], d["preds"]

def eval_run(cfg, seq_name, frame_ids, preds, with_source_pseudo=True):
    """AP50/mAP contre la vérité terrain VisDrone (classes mappées) et contre les détections de la SOURCE (pseudo-GT)."""
    mode = cfg["CLASS_MODE"]; thr = cfg["AP_IOU_THRESHOLDS"]
    gt, ign = gt_to_eval(load_gt(cfg, seq_name), GT_MAP[mode])
    pred_eval = preds_to_eval(dict(zip(frame_ids, preds)), PRED_MAP[mode])
    r = evaluate(pred_eval, gt, ign, thr, cfg["IGNORE_IOA"])
    out = {"ap50_gt": r["ap50"], "map_gt": r["map"], "n_gt": r["n_gt"], "n_pred_kept": r["n_pred"],
           "eval_labels": ",".join(r["labels"])}
    if with_source_pseudo and (paths(cfg).detections / f"ref_source_yuv_{seq_name}.json").exists():
        fids, rp = load_detections(cfg, f"ref_source_yuv_{seq_name}")
        pg = {f: [(l, b) for l, s, b in v] for f, v in preds_to_eval(dict(zip(fids, rp)), PRED_MAP[mode], cfg["PSEUDO_GT_CONF"]).items()}
        r2 = evaluate(pred_eval, pg, {}, thr, cfg["IGNORE_IOA"])
        out.update({"ap50_vs_source": r2["ap50"], "map_vs_source": r2["map"]})
    return out

def roundtrip_check(cfg, ff, codec, enc_names, dec_names):
    enc = codec["encoder"]
    if enc not in enc_names:
        return False, f"encodeur {enc} absent de ce FFmpeg"
    need_dec = {"libx264": "h264", "libx265": "hevc", "libvvenc": "vvc"}.get(enc)
    if need_dec and need_dec not in dec_names:
        return False, f"décodeur « {need_dec} » absent de ce FFmpeg (VVC non exploitable)"
    tmp = Path(tempfile.mkdtemp(prefix="ecovcm_rt_"))
    try:
        y4m, bs = tmp / "t.y4m", tmp / "t.bin"
        rc, _, err = run_simple([ff["ffmpeg"], "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                                 "testsrc2=size=320x192:rate=30", "-frames:v", "4", "-pix_fmt", "yuv420p",
                                 "-f", "yuv4mpegpipe", str(y4m)])
        if rc != 0:
            return False, "génération de la vidéo de test impossible : " + err[-200:]
        r = run_monitored(build_encode_cmd(cfg, ff, codec, codec["values"][0], y4m, bs), timeout=300)
        if r["returncode"] != 0 or not bs.exists() or bs.stat().st_size == 0:
            return False, "encodage échoué : " + r["stderr"][-250:]
        r = run_monitored(build_decode_cmd(cfg, ff, codec, bs), timeout=300)
        if r["returncode"] != 0:
            return False, "décodage échoué : " + r["stderr"][-250:]
        r = run_monitored(build_decode_cmd(cfg, ff, codec, bs, tmp / "d_%03d.png"), timeout=300)
        n = len(list(tmp.glob("d_*.png")))
        if r["returncode"] != 0 or n != 4:
            return False, f"extraction des images échouée ({n}/4) : " + r["stderr"][-200:]
        return True, f"aller-retour OK ({bs.stat().st_size} octets pour 4 images)"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def enabled_codecs(cfg):
    f = paths(cfg).results / "codecs_status.json"
    if not f.exists():
        raise FileNotFoundError("codecs_status.json absent : exécuter la section 12 (vérification des encodeurs).")
    st = json.loads(f.read_text())
    return [c for c in cfg["CODECS"] if st.get(c["name"], {}).get("ok")]


# ═════════════════════════ V8 : outils ajoutés ═════════════════════════
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

def ivf_payload_bytes(path):
    """Octets de charge utile d'un fichier IVF (AV1) : somme des tailles de trames, sans l'en-tête de fichier (32 o) ni les
    en-têtes de trame (12 o). Retourne (payload, n_trames, overhead). Lève ValueError si le fichier n'est pas un IVF cohérent."""
    data = Path(path).read_bytes()
    if data[:4] != b"DKIF" or len(data) < 32:
        raise ValueError("pas un fichier IVF")
    hdr = int.from_bytes(data[6:8], "little"); pos, n, payload = hdr, 0, 0
    while pos + 12 <= len(data):
        sz = int.from_bytes(data[pos:pos + 4], "little"); pos += 12
        if pos + sz > len(data):
            raise ValueError("IVF tronqué")
        payload += sz; pos += sz; n += 1
    if pos != len(data):
        raise ValueError("octets résiduels après la dernière trame IVF")
    return payload, n, len(data) - payload

def stream_sizes(path, encoder):
    """(octets du conteneur tel qu'écrit, octets de charge utile, nombre de trames IVF ou None).
    H.264/HEVC : flux élémentaire Annex-B écrit tel quel (aucun conteneur) ; AV1 : IVF (en-têtes retirés de la charge utile)."""
    size = Path(path).stat().st_size
    if encoder in ("libsvtav1", "libaom-av1"):
        payload, n, _ = ivf_payload_bytes(path)
        return size, payload, n
    return size, size, None


# ───────────────────────── V10 : sélection des séquences d'analyse par RÈGLE FIXE (aucun tirage au hasard, aucun résultat consulté)
def select_density_bins(root, split, n, exclude=(), frames_per_seq=24, start_offset=0, frame_step=1):
    """Règle écrite AVANT calcul (docs/AMENDEMENT_V10_TRAIN10.md) : parmi les séquences annotées du split `split` (nom EXACT du dossier) qui ont >= frames_per_seq images
    dans la fenêtre retenue et au moins une boîte, hors `exclude` (séquences de développement), on trie par (boîtes par image, nom), on découpe en `n` groupes de tailles égales
    (np.array_split) et on prend l'élément MÉDIAN de chaque groupe. Retourne (noms, table des candidats avec le groupe). Déterministe : mêmes données => mêmes séquences."""
    import pandas as pd
    mini = {"START_OFFSET": start_offset, "FRAME_STEP": frame_step, "FRAMES_PER_SEQ": frames_per_seq}
    seqs = [s for s in list_sequences(root, split) if s["name"] not in set(exclude) and s["ann_file"] is not None]
    prof = pd.DataFrame([sequence_profile(s, mini) for s in seqs])
    if prof.empty:
        raise RuntimeError(f"aucune séquence annotée dans le split « {split} » (dossier introuvable ou vide)")
    prof = prof[(prof.n_frames_window >= frames_per_seq) & (prof.boxes_per_frame > 0)].sort_values(["boxes_per_frame", "name"]).reset_index(drop=True)
    if len(prof) < n:
        raise RuntimeError(f"seulement {len(prof)} séquences éligibles dans « {split} » pour {n} demandées")
    groups = np.array_split(np.arange(len(prof)), n); chosen = [int(g[len(g) // 2]) for g in groups]
    prof["bin"] = -1
    for b, g in enumerate(groups):
        prof.loc[g, "bin"] = b
    prof["selected"] = prof.index.isin(chosen)
    return list(prof.loc[chosen, "name"]), prof


# ───────────────────────── grille T10 : règle fixe appliquée au tableau de calibration de développement (docs/AMENDEMENT_V10_TRAIN10.md)
GRID_T10_TARGETS = (0.95, 0.90, 0.80, 0.50)

def grid_from_dev_table(report_csv, targets=GRID_T10_TARGETS):
    """Pour chaque codec, une valeur de CRF par cible de rétention : parmi les valeurs mesurées sur les séquences de DÉVELOPPEMENT (jamais sur
    les séquences d'analyse), celle dont la rétention d'AP50 est la plus proche de la cible ; valeur déjà prise exclue ; égalité → CRF le plus élevé.
    Renvoie {codec: [valeurs triées]}. Aucune donnée d'analyse n'est lue."""
    import pandas as _pd
    d = _pd.read_csv(report_csv); out = {}
    for codec, g in d.groupby("codec"):
        pick = []
        for t in targets:
            cand = g[~g["value"].isin(pick)].copy(); cand["dist"] = (cand["ap_retention"] - t).abs()
            cand = cand.sort_values(["dist", "value"], ascending=[True, False])
            pick.append(int(cand.iloc[0]["value"]))
        out[str(codec)] = sorted(pick)
    return out
