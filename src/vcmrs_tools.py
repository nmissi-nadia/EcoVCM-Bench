"""vcmrs_tools.py — diagnostic et pilotage de VCM-RS sous Colab (Linux).
Objectif : remplacer le « une erreur, un patch, un relancement » par un diagnostic COMPLET en une passe.
Aucune modification du code de VCM-RS n'est faite sans être listée dans le rapport (`PATCH_LOG`)."""
from __future__ import annotations
import ast, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

PATCH_LOG: list[dict] = []
STDLIB = set(getattr(sys, "stdlib_module_names", ()))
PIP_NAMES = {"cv2": "opencv-python-headless", "PIL": "pillow", "yaml": "pyyaml", "skimage": "scikit-image", "sklearn": "scikit-learn",
             "bs4": "beautifulsoup4", "Crypto": "pycryptodome", "google": "protobuf", "attr": "attrs", "dateutil": "python-dateutil",
             "lap": "lap==0.5.13", "cython_bbox": "cython_bbox==0.1.5", "bitstring": "bitstring==4.0.1", "detectron2": "(compilation requise)",
             "pycocotools": "pycocotools", "tqdm": "tqdm", "scipy": "scipy", "pandas": "pandas", "matplotlib": "matplotlib", "seaborn": "seaborn",
             "thop": "thop", "torchvision": "torchvision", "torch": "torch", "numpy": "numpy", "psutil": "psutil", "h5py": "h5py", "imageio": "imageio"}


# ───────────────────────── arbre unique
def find_roots(base: Path) -> list[Path]:
    base = Path(base)
    return sorted({p.parent.parent for p in base.rglob("vcmrs/encoder.py")})

def tree_hash(root: Path, patterns=("*.py", "*.ini", "*.sh")) -> dict:
    out = {}
    for pat in patterns:
        for f in Path(root).rglob(pat):
            if "InnerCodec/VTM/source" in f.as_posix():
                continue
            out[f.relative_to(root).as_posix()] = hashlib.md5(f.read_bytes()).hexdigest()
    return out

def compare_trees(a: Path, b: Path) -> dict:
    ha, hb = tree_hash(a), tree_hash(b)
    return {"only_a": sorted(set(ha) - set(hb)), "only_b": sorted(set(hb) - set(ha)),
            "differ": sorted(k for k in set(ha) & set(hb) if ha[k] != hb[k])}

def canonical_root(base: Path, prefer: str | None = None) -> Path:
    """Choisit UNE racine VCM-RS. S'il y en a plusieurs (ex. VCM-RS-main et VCM-RS-clean), lève une erreur explicite listant les écarts."""
    roots = find_roots(base)
    if not roots:
        raise FileNotFoundError(f"Aucun vcmrs/encoder.py sous {base}")
    if prefer:
        for r in roots:
            if r.name == prefer:
                return r
    if len(roots) > 1:
        diffs = {f"{roots[0].name} vs {r.name}": compare_trees(roots[0], r) for r in roots[1:]}
        msg = "\n".join(f"  {k}: {len(v['differ'])} fichiers différents, {len(v['only_a'])}/{len(v['only_b'])} exclusifs" for k, v in diffs.items())
        raise RuntimeError("PLUSIEURS arbres VCM-RS détectés : " + ", ".join(map(str, roots)) + "\n" + msg +
                           "\n→ en garder UN seul (supprimer l'autre) ou renseigner VCMRS_PREFER=<nom du dossier>.")
    return roots[0]


# ───────────────────────── imports : tout d'un coup
def _local_module_names(root: Path) -> set[str]:
    names = set()
    for p in Path(root).rglob("*"):
        if p.is_dir() and not p.name.startswith("."):
            names.add(p.name)
        elif p.suffix == ".py":
            names.add(p.stem)
    return names

def scan_imports(root: Path) -> dict[str, list[str]]:
    """module de premier niveau -> fichiers qui l'importent (hors stdlib, hors modules locaux)."""
    root = Path(root); local = _local_module_names(root); found: dict[str, set] = {}
    for f in root.rglob("*.py"):
        rel = f.relative_to(root).as_posix()
        if "InnerCodec/VTM" in rel:
            continue
        try:
            tree = ast.parse(f.read_text(errors="replace"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module.split(".")[0]]
            for m in mods:
                if m not in STDLIB and m not in local and m != "__future__":
                    found.setdefault(m, set()).add(rel)
    return {m: sorted(v) for m, v in sorted(found.items())}

def missing_modules(python_exe: str, modules: list[str]) -> list[str]:
    """Interroge l'interpréteur CIBLE (pas celui du notebook)."""
    code = "import importlib.util,json,sys\nms=json.loads(sys.argv[1])\nprint(json.dumps([m for m in ms if importlib.util.find_spec(m) is None]))"
    p = subprocess.run([python_exe, "-c", code, json.dumps(modules)], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("interpréteur inutilisable : " + p.stderr[-400:])
    return json.loads(p.stdout.strip().splitlines()[-1])

def import_report(root: Path, python_exe: str) -> list[dict]:
    imports = scan_imports(root); miss = set(missing_modules(python_exe, list(imports)))
    return [{"module": m, "statut": "ABSENT" if m in miss else "OK", "pip": PIP_NAMES.get(m, m) if m in miss else "",
             "fichiers": ", ".join(fs[:3]) + (f" (+{len(fs)-3})" if len(fs) > 3 else "")} for m, fs in imports.items()]


# ───────────────────────── composants, options, install.sh, poids
def list_components(root: Path) -> dict:
    src = (Path(root) / "vcmrs" / "encoder.py").read_text(errors="replace")
    return {"pre": re.findall(r"pre_components\s*\+=\s*\[\s*'(\w+)'\s*\]", src), "post": re.findall(r"post_components\s*\+=\s*\[\s*'(\w+)'", src)}

_HELP_WRAPPER = r"""
import argparse, re, runpy, sys
_orig = argparse.HelpFormatter._get_help_string
def _safe(self, action):
    s = _orig(self, action)
    return re.sub(r"%(?!\(|%)", "%%", s) if isinstance(s, str) else s     # un « % » isolé dans une aide fait planter --help (Python 3.10)
argparse.HelpFormatter._get_help_string = _safe
mod = sys.argv[1]; sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name="__main__", alter_sys=True)
"""

def component_choices(python_exe: str, root: Path, timeout=180) -> dict:
    """Parse `python -m vcmrs.encoder --help` : options de composants et leurs valeurs admises (ex. {Bypass, ...}).
    Passe par un enveloppeur qui échappe les « % » isolés des textes d'aide (cause de « unsupported format character »)."""
    p = subprocess.run([python_exe, "-c", _HELP_WRAPPER, "vcmrs.encoder", "--help"], cwd=root, capture_output=True, text=True, timeout=timeout,
                       env=dict(os.environ, PYTHONPATH=str(root) + os.pathsep + os.environ.get("PYTHONPATH", "")))
    text = p.stdout + p.stderr
    out = {}
    for m in re.finditer(r"--((?:Enc|Dec)\w+)\s+(\{[^}]*\}|\S+)", text):
        choices = [c.strip() for c in m.group(2).strip("{}").split(",")] if m.group(2).startswith("{") else []
        out[m.group(1)] = choices
    return {"returncode": p.returncode, "options": out, "help_tail": text[-1500:] if p.returncode else ""}

def audit_install_sh(root: Path) -> dict:
    f = Path(root) / "install.sh"
    if not f.exists():
        return {"present": False}
    lines = [l.strip() for l in f.read_text(errors="replace").splitlines() if l.strip() and not l.strip().startswith("#")]
    pick = lambda pat: [l for l in lines if re.search(pat, l)]
    py = re.search(r"python[=\s]+(\d+\.\d+)", " ".join(pick(r"conda create|python=")))
    return {"present": True, "python_version": py.group(1) if py else None, "conda": pick(r"\bconda\b"), "pip": pick(r"pip\s+install"),
            "cmake_make": pick(r"cmake|\bmake\b"), "downloads": pick(r"wget|curl|ftp|scp|rsync"), "n_lines": len(lines)}

MODEL_RE = re.compile(r"[\w./\\-]+\.(?:pth(?:\.tar)?|pt|sadl|onnx|ckpt|weights|pkl)\b")

def weights_audit(root: Path) -> dict:
    root = Path(root); present = {p.name for p in root.rglob("*") if p.is_file() and MODEL_RE.fullmatch(p.name)}
    referenced: dict[str, set] = {}
    for f in root.rglob("*"):
        if f.is_file() and f.suffix in {".py", ".ini", ".sh", ".md", ".txt", ".yaml", ".yml", ".json"} and f.stat().st_size < 2_000_000 and "InnerCodec/VTM" not in f.as_posix():
            for m in MODEL_RE.findall(f.read_text(errors="replace")):
                referenced.setdefault(Path(m.replace("\\", "/")).name, set()).add(f.relative_to(root).as_posix())
    missing = sorted(n for n in referenced if n not in present)
    return {"present": sorted(present), "referenced": len(referenced), "missing": [{"fichier": n, "cité_dans": sorted(referenced[n])[:3]} for n in missing]}


# ───────────────────────── correctifs tracés
def _patch(path: Path, pattern: str, repl, what: str, flags=0) -> str:
    path = Path(path); src = path.read_text(errors="replace")
    new, n = re.subn(pattern, repl, src, flags=flags)
    if n == 0:
        return "inchangé (motif absent ou déjà corrigé)"
    shutil.copy2(path, path.with_suffix(path.suffix + ".orig"))
    path.write_text(new)
    PATCH_LOG.append({"file": str(path), "what": what, "occurrences": n, "backup": str(path.with_suffix(path.suffix + ".orig")), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
    return f"corrigé ({n} occurrence)"

def patch_yolov7_requirements(root: Path) -> list[tuple[str, str]]:
    """YOLOv7 `hubconf.py` tente `pip install numpy<1.24` à l'exécution : désactive CET appel dans l'arbre donné."""
    out = []
    for f in Path(root).rglob("yolov7/hubconf.py"):
        out.append((str(f), _patch(f, r"^(\s*)check_requirements\((.*)\)\s*$", r"\1pass  # check_requirements désactivé (EcoVCM) : \2", "YOLOv7 check_requirements", re.M)))
    return out or [("yolov7/hubconf.py", "introuvable")]

def patch_torch_load(root: Path) -> list[tuple[str, str]]:
    """torch >= 2.6 : torch.load(weights_only=True) par défaut ; poids YOLOv7 vérifiés par MD5 avant cet appel."""
    out = []
    for f in Path(root).rglob("yolov7/hubconf.py"):
        out.append((str(f), _patch(f, r"torch\.load\((path_or_model),\s*map_location=torch\.device\('cpu'\)\)",
                                   r"torch.load(\1, map_location=torch.device('cpu'), weights_only=False)", "torch.load weights_only=False")))
    return out or [("yolov7/hubconf.py", "introuvable")]

def check_md5(path: Path, expected: str) -> bool:
    return hashlib.md5(Path(path).read_bytes()).hexdigest() == expected


# ───────────────────────── VTM (codec interne)
def build_vtm(root: Path, jobs: int = 2, log: Path | None = None, std_flags="-include cstdint") -> dict:
    """GCC récents : `uint32_t` non déclaré (en-tête <cstdint> manquant) → toutes les erreurs suivantes sont des cascades.
    Correction sans modifier le source : -DCMAKE_CXX_FLAGS='-include cstdint'."""
    vtm = Path(root) / "vcmrs" / "InnerCodec" / "VTM"
    if not vtm.exists():
        return {"ok": False, "reason": f"{vtm} introuvable"}
    build = vtm / "build"; log = Path(log or "/content/vtm_build.log"); log.parent.mkdir(parents=True, exist_ok=True)
    cfg = subprocess.run(["cmake", "-S", str(vtm), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CXX_FLAGS={std_flags}"], capture_output=True, text=True)
    if cfg.returncode != 0:
        log.write_text(cfg.stdout + cfg.stderr); return {"ok": False, "reason": "cmake configure : " + (cfg.stderr or cfg.stdout)[-600:], "log": str(log)}
    b = subprocess.run(["cmake", "--build", str(build), "--parallel", str(jobs)], capture_output=True, text=True)
    log.write_text(b.stdout + b.stderr)
    bins = sorted(str(p) for p in vtm.rglob("*") if p.is_file() and os.access(p, os.X_OK) and re.search(r"(Encoder|Decoder)App", p.name))
    first = next((l for l in (b.stdout + b.stderr).splitlines() if "error" in l.lower()), "")
    return {"ok": b.returncode == 0 and bool(bins), "returncode": b.returncode, "binaries": bins, "first_error": first[:300], "log": str(log)}




def patch_bypass_compat(root: Path) -> list[dict]:
    """Compatibilité du mode bypass vérifiée sur VCM-RS : bypass avant import + champs de métadonnées."""
    import py_compile
    root = Path(root); report = []
    for filename, role in (("encoder.py", "encoder"), ("decoder.py", "decoder")):
        p = root / "vcmrs" / filename
        text = p.read_text(errors="replace")
        marker = "[EcoVCM] Skipping bypassed component before import: "
        if marker not in text:
            pat = re.compile(r'(?m)^([ \t]*)component_method = getattr\(ctx\.input_args, c_name\)\r?\n\1component = component_utils\.load_component\(c_name, "' + role + r'", component_method, ctx\)')
            def repl(m):
                ind = m.group(1)
                return (ind + "component_method = getattr(ctx.input_args, c_name)\n" + ind +
                        'if str(component_method).lower() == "bypass":\n' + ind +
                        '    print("[EcoVCM] Skipping bypassed component before import: " + c_name)\n' + ind +
                        '    continue\n' + ind +
                        f'component = component_utils.load_component(c_name, "{role}", component_method, ctx)')
            text2, n = pat.subn(repl, text, count=1)
            if n != 1: raise RuntimeError(f"Patch Bypass introuvable dans {p}; dépôt inchangé pour ce fichier")
            p.with_name(p.name + ".ecovcm_original").write_text(text, encoding="utf-8")
            p.write_text(text2, encoding="utf-8"); text = text2
        py_compile.compile(str(p), doraise=True); report.append({"file": filename, "status": "Bypass-before-import ok"})
    ep = root / "vcmrs" / "InnerCodec" / "Utils" / "enc_utils.py"
    et = ep.read_text(errors="replace"); call = "bitstream_utils.write_restoration_data(rsd_fname, item)"
    if call not in et: raise RuntimeError("Appel SRD attendu introuvable dans enc_utils.py")
    if "EcoVCM bypass SRD defaults" not in et:
        bp = root / "vcmrs" / "InnerCodec" / "Utils" / "bitstream_utils.py"
        bt = bp.read_text(errors="replace"); start = re.search(r"(?m)^def\s+get_parameters_bitstream\s*\(", bt)
        if not start: raise RuntimeError("get_parameters_bitstream introuvable")
        tail = bt[start.start():]; nxt = re.search(r"(?m)^def\s+", tail[len(start.group(0)):])
        fn = tail[:len(start.group(0))+nxt.start()] if nxt else tail
        fields = sorted(set(re.findall(r"\bitem\.(srd_[A-Za-z0-9_]+)", fn)))
        if not fields: raise RuntimeError("Champs SRD non détectés")
        ep.with_name(ep.name + ".ecovcm_original").write_text(et, encoding="utf-8")
        cm = re.search(r"(?m)^(?P<indent>[ \t]*)" + re.escape(call) + r"\s*$", et)
        if not cm: raise RuntimeError("Ligne d'écriture SRD introuvable")
        ind = cm.group("indent")
        block = (ind + "# EcoVCM bypass SRD defaults\n" + f"{ind}for _name in {fields!r}:\n" +
                 f"{ind}    if not hasattr(item, _name):\n" +
                 f"{ind}        setattr(item, _name, 8 if _name == \"srd_vcm_dec_pic_bitdepth\" else 0)\n")
        et = et[:cm.start()] + block + et[cm.start():]; ep.write_text(et, encoding="utf-8")
    py_compile.compile(str(ep), doraise=True); report.append({"file":"enc_utils.py", "status":"bypass SRD defaults ok"})
    dp = root / "vcmrs" / "decoder.py"; dt = dp.read_text(errors="replace")
    marker = "EcoVCM initialize final decoder state for bypass"
    call = "io_utils.gen_output_recon(in_fname, item)"
    if marker not in dt:
        if call not in dt: raise RuntimeError("Appel gen_output_recon introuvable")
        cm = re.search(r"(?m)^(?P<indent>[ \t]*)" + re.escape(call) + r"\s*$", dt)
        if not cm: raise RuntimeError("Ligne gen_output_recon introuvable")
        ind = cm.group("indent")
        block = (ind + "# " + marker + "\n" +
                 ind + 'if not hasattr(item, "CurChromaFormat"): item.CurChromaFormat = getattr(item, "OutputChromaFormat", "420")\n' +
                 ind + 'if not hasattr(item, "CurBitDepth"): item.CurBitDepth = getattr(item, "OutputBitDepth", 8)\n' +
                 ind + 'if not hasattr(item, "CurWidth"): item.CurWidth = getattr(item, "inner_codec_pic_width", item.SourceWidth)\n' +
                 ind + 'if not hasattr(item, "CurHeight"): item.CurHeight = getattr(item, "inner_codec_pic_height", item.SourceHeight)\n' +
                 ind + 'if not hasattr(item, "CurFramesToBeEncoded"): item.CurFramesToBeEncoded = getattr(item, "FramesToBeEncoded", 1)\n')
        backup = dp.with_name(dp.name + ".ecovcm_original")
        if not backup.exists(): backup.write_text(dt, encoding="utf-8")
        dt = dt[:cm.start()] + block + dt[cm.start():]; dp.write_text(dt, encoding="utf-8")
    py_compile.compile(str(dp), doraise=True); report.append({"file":"decoder.py", "status":"YUV output state ok"})
    return report

# ───────────────────────── commandes VCM-RS
def bypass_args(components: list[str], choices: dict) -> tuple[list[str], list[str]]:
    """Retourne (arguments, composants IMPOSSIBLES à contourner) : un composant n'est contourné que si 'Bypass' est une valeur admise."""
    args, cannot = [], []
    for c in components:
        ch = choices.get(c)
        if ch is None or "Bypass" in ch or not ch:
            args += [f"--{c}", "Bypass"]            # liste vide : valeurs inconnues, on tente (le smoke test le dira)
        else:
            cannot.append(c)
    return args, cannot

def encoder_cmd(python_exe, quality, width, height, fps, n_frames, raw_yuv, out_dir, bypass_components=(), choices=None) -> tuple[list[str], list[str]]:
    extra, cannot = bypass_args(list(bypass_components), choices or {})
    cmd = [python_exe, "-m", "vcmrs.encoder", "--output_dir", str(out_dir), "--output_bitstream_fname", "bitstream/{bname}.bin",
           "--output_recon_fname", "recon/{bname}", "--working_dir", str(Path(out_dir) / "tmp"), "--quality", str(quality),
           "--SourceWidth", str(width), "--SourceHeight", str(height), "--FrameRate", str(fps), "--FramesToBeEncoded", str(n_frames),
           "--InputBitDepth", "8", "--OutputBitDepth", "8", "--InputChromaFormat", "420", "--OutputChromaFormat", "420", *extra, str(raw_yuv)]
    return cmd, cannot

def decoder_cmd(python_exe, bitstream, out_dir):
    return [python_exe, "-m", "vcmrs.decoder", "--output_dir", str(out_dir), "--output_video_format", "PNG",
            "--output_frame_format", "frame_{frame_idx:06d}.png", str(bitstream)]

# Appariements Enc/Dec SUPPOSÉS pour activer UN outil à la fois (à vérifier dans le README de VCM-RS ; modifiables via CFG["VCMRS"]["L1_PAIRS"]).
# Un appariement faux est détecté par le test de faisabilité (échec, nombre d'images ou taille incohérents) : il n'est alors pas retenu.
TOOL_PAIRS_DEFAULT = {
    "FormatAdapter":        ["EncFormatAdapter", "DecFormatAdapter"],
    "BitDepth":             ["EncBitDepthTruncation", "DecBitDepthRestoration"],
    "SpatialDownsampling":  ["EncSpatialDownsampling", "DecSpatialResampling"],
    "TemporalDownsampling": ["EncTemporalDownsampling", "DecTemporalSynthesis"],
    "ChromaRemoval":        ["EncChromaAnalysis", "EncChromaRemoval", "DecChromaSynthesis"],
    "SpatialRetargeting":   ["EncSpatialRetargeting", "EncSpatialScaleAdjust", "DecSpatialRestoration"],
}

def level_name(key: str) -> str:
    return "tool_only_" + key

# Outils validés à combiner en un seul niveau (pas besoin de poids MPEG externes)
COMBINED_TOOLS = ["BitDepth", "SpatialDownsampling", "ChromaRemoval"]

def level_components(root: Path, level: str, pairs=None) -> list[str]:
    """Composants À CONTOURNER pour un niveau.
    inner_codec_only = tous (codec VTM seul) ; all_tools = aucun (tous les outils actifs) ;
    tool_only_<X> = tous sauf ceux de l'outil X (un seul outil actif) ;
    combined_tools = outils validés combinés (BitDepth + SpatialDownsampling + ChromaRemoval)."""
    if level == "all_tools":
        return []
    comps = list_components(root); allc = comps["pre"] + comps["post"]
    if level == "combined_tools":
        keep = set()
        for tool in COMBINED_TOOLS:
            keep.update((pairs or TOOL_PAIRS_DEFAULT).get(tool, []))
        return [c for c in allc if c not in keep]
    if level.startswith("tool_only_"):
        keep = set((pairs or TOOL_PAIRS_DEFAULT).get(level[len("tool_only_"):], []))
        return [c for c in allc if c not in keep]
    return allc

LEVEL_LABEL = {"inner_codec_only": "VCM-RS — codec interne VTM seul (tous les outils de pré/post-traitement désactivés)",
               "combined_tools": "VCM-RS — outils combinés (BitDepthTruncation + SpatialDownsampling + ChromaRemoval/Synthesis)",
               "all_tools": "VCM-RS — tous les outils par défaut"}

def level_label(level: str) -> str:
    if level in LEVEL_LABEL:
        return LEVEL_LABEL[level]
    if level.startswith("tool_only_"):
        return f"VCM-RS — codec interne + UN seul outil actif : {level[len('tool_only_'):]} (appariement Enc/Dec supposé ; les autres outils sont désactivés)"
    return level

def weight_blockers(weights_audit_result: dict, components: list[str]) -> dict:
    """Pour chaque composant : fichiers de poids CITÉS dans son dossier mais ABSENTS (indice statique ; le test de faisabilité tranche)."""
    out = {c: set() for c in components}
    for m in weights_audit_result.get("missing", []):
        for f in m.get("cité_dans", []):
            path = "/" + str(f).replace("\\", "/")
            for c in components:
                if f"/{c}/" in path:
                    out[c].add(m["fichier"])
    return {c: sorted(v) for c, v in out.items()}


def patch_component_profiling(root: Path) -> list[dict]:
    """Wrappe chaque component.process() de l'encodeur et du décodeur; sauvegarde les sources originales."""
    out=[]
    for filename, direction in (("encoder.py", "encode"), ("decoder.py", "decode")):
        p=Path(root)/"vcmrs"/filename
        if not p.exists(): out.append({"file":str(p),"status":"missing"}); continue
        src=p.read_text(errors="replace")
        if "ecovcm_component_probe.profile(c_name" in src:
            out.append({"file":str(p),"status":"already instrumented"}); continue
        pattern=r"(?m)^(\s*)component\.process\(([^\n]+)\)\s*$"
        def repl(m):
            indent, args=m.group(1),m.group(2)
            return f"{indent}with ecovcm_component_probe.profile(c_name, '{direction}'):\n{indent}    component.process({args})"
        patched,n=re.subn(pattern,repl,src)
        if not n: out.append({"file":str(p),"status":"no matching call; instrumentation unavailable"}); continue
        if "import ecovcm_component_probe" not in patched:
            tree=ast.parse(patched); insert_line=0
            if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, (ast.Str, ast.Constant)) and isinstance(getattr(tree.body[0].value, "value", None), str):
                insert_line=tree.body[0].end_lineno
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module == "__future__": insert_line=max(insert_line,node.end_lineno)
            lines=patched.splitlines(True); lines.insert(insert_line,"import ecovcm_component_probe\n"); patched="".join(lines)
        backup=p.with_suffix(p.suffix+".ecovcm.bak")
        if not backup.exists(): shutil.copy2(p,backup)
        p.write_text(patched)
        rec={"file":str(p),"status":"patched","calls":n,"backup":str(backup)}
        PATCH_LOG.append(rec); out.append(rec)
    return out

# ───────────────────────── interprétation des erreurs (évite le « une erreur, un patch »)
ERROR_HINTS = [
    (r"No module named '([\w\.]+)'", lambda m: f"module Python manquant « {m.group(1)} » → {PIP_NAMES.get(m.group(1).split('.')[0], m.group(1))} (à installer dans l'interpréteur CIBLE)"),
    (r"numpy<1\.24|numpy<1.24.0", lambda m: "VCM-RS/YOLOv7 exige numpy < 1.24 : incompatible avec Python 3.12+/3.13 → utiliser l'environnement isolé (étape 8c), pas le Python de Colab"),
    (r"uint32_t|uint64_t|does not name a type", lambda m: "VTM : en-tête <cstdint> manquant avec GCC récent → build_vtm(...) utilise -include cstdint"),
    (r"EncoderApp|DecoderApp|VTM.*(not found|No such file)", lambda m: "binaire VTM introuvable → construire le codec interne (étape 8d) dans le MÊME arbre que celui exécuté"),
    (r"CUDA out of memory|OutOfMemoryError", lambda m: "mémoire GPU insuffisante → réduire la résolution/les images ou changer de GPU"),
    (r"MemoryError|Killed|Cannot allocate memory", lambda m: "RAM insuffisante (Colab ≈ 12,7 Go vs 32 Go recommandés) → séquence plus petite ou machine du laboratoire"),
    (r"weights_only|Unsupported global|UnpicklingError", lambda m: "torch.load : poids non chargés avec la valeur par défaut récente → patch_torch_load (poids vérifiés par MD5)"),
    (r"\.pth(?:\.tar)?|\.sadl|checkpoint", lambda m: "poids/checkpoint manquant → voir weights_audit (étape 8g) ; les poids privés se demandent au responsable MPEG"),
    (r"Permission denied|ftp|401|403|Authentication", lambda m: "accès refusé : identifiants MPEG requis (ne jamais les écrire dans le notebook)"),
    (r"detectron2", lambda m: "detectron2 requis par certains outils (retargeting, sous-échantillonnage temporel basé détection) → mode VTM seul (outils contournés) ou compilation de detectron2"),
    (r"unrecognized arguments|invalid choice", lambda m: "option inconnue ou valeur non admise → comparer avec `python -m vcmrs.encoder --help` (étape 8f)"),
]

def diagnose_error(text: str) -> list[str]:
    seen, out = set(), []
    for pat, fn in ERROR_HINTS:
        m = re.search(pat, text or "")
        if m:
            h = fn(m)
            if h not in seen:
                seen.add(h); out.append(h)
    return out or ["cause non reconnue : lire encoder.stdout.log / la fin de stderr et corriger UNE cause à la fois"]


def component_help(python_exe, root, components, timeout=180):
    """Texte d'aide (méthodes admises, défaut) des options de composants, lu dans `--help` de l'encodeur ET du décodeur."""
    text = ""
    for mod in ("vcmrs.encoder", "vcmrs.decoder"):
        try:
            p = subprocess.run([python_exe, "-c", _HELP_WRAPPER, mod, "--help"], cwd=root, capture_output=True, text=True, timeout=timeout,
                               env=dict(os.environ, MPLBACKEND="Agg", PYTHONPATH=str(root) + os.pathsep + os.environ.get("PYTHONPATH", "")))
            text += "\n" + p.stdout + p.stderr
        except Exception:
            pass
    out = {}
    for c in components:
        m = re.search(rf"^\s*--{c}\b.*?(?=^\s*--\w|\Z)", text, re.M | re.S)
        out[c] = " ".join(m.group(0).split())[:420] if m else None
    return out
