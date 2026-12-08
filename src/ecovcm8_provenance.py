"""ecovcm8_provenance.py — traçabilité (corrige M10) : versions exactes, configuration, empreintes des fichiers. Lecture seule hors écriture de results/provenance_*.
Rien n'est deviné : une information absente est écrite « NON TROUVÉ »."""
from __future__ import annotations
import hashlib, json, os, platform, re, shutil, subprocess, sys
from pathlib import Path
import ecovcm8_lib as L

def _sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout); return r.stdout.strip()
    except Exception as e:
        return f"NON TROUVÉ ({e!r})"

def source_hashes():
    here = Path(__file__).resolve().parent
    return {p.name: L.sha256_file(p) for p in sorted(here.glob("*.py"))}

def encoder_in_stream(path):
    """Version d'encodeur lue dans le flux (SEI x264/x265) ; SVT-AV1 : chaîne du conteneur si présente. « NON TROUVÉ » sinon."""
    try:
        txt = Path(path).read_bytes()[:30000].decode("latin-1")
    except Exception:
        return "NON TROUVÉ (fichier illisible)"
    m = re.search(r"(x264 - core \d+[^\x00]{0,100}|x265 \(build \d+\)[^\x00]{0,100}|SVT-AV1[^\x00]{0,60})", txt)
    return m.group(1)[:200] if m else "NON TROUVÉ dans les 30 premiers Ko"

def manifest(cfg, ff=None):
    P = L.paths(cfg); out = {"created_utc": L.utc_now(), "protocol_hash": L.exp_hash(cfg), "profile": cfg.get("PROFILE"), "python": sys.version, "platform": platform.platform()}
    out["config"] = cfg; out["src_sha256"] = source_hashes()
    if ff is None:
        try:
            ff = L.setup_ffmpeg(cfg)
        except Exception as e:
            ff = None; out["ffmpeg"] = f"NON TROUVÉ ({e})"
    if ff:
        out["ffmpeg_version"] = ff["version"]; out["ffmpeg_configure"] = _sh(f'"{ff["ffmpeg"]}" -hide_banner -version | sed -n 2p')[:900]
    out["system_packages"] = _sh("dpkg -l 2>/dev/null | grep -i -E ' (libx264|libx265|libsvtav1|libaom|libvpx)' | awk '{print $2\" \"$3}'") or "NON TROUVÉ"
    out["encoder_in_stream"] = {}
    for c in cfg["CODECS"]:
        bs = next(iter(sorted(P.bitstreams.glob(f"*__{c['name']}__*"))), None)
        out["encoder_in_stream"][c["name"]] = encoder_in_stream(bs) if bs else "aucun flux encore"
    out["hardware"] = L.hardware_info(cfg); out["nvidia_smi"] = _sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader") or "NON TROUVÉ"
    pk = {}
    for mod in ("numpy", "pandas", "scipy", "cv2", "torch", "ultralytics", "skimage", "pycocotools", "psutil", "pynvml"):
        try:
            m = __import__(mod); pk[mod] = getattr(m, "__version__", "version non exposée")
        except Exception:
            pk[mod] = "non installé"
    out["packages"] = pk
    out["detector_info"] = json.loads((P.results / "detector_info.json").read_text()) if (P.results / "detector_info.json").exists() else "NON TROUVÉ"
    caps = P.results / "energy_capabilities.json"; out["energy_capabilities"] = json.loads(caps.read_text()) if caps.exists() else "NON TROUVÉ"
    return out

def vcmrs_info(root):
    root = Path(root); o = {"root": str(root)}
    o["git_commit"] = _sh(f'git -C "{root}" rev-parse HEAD 2>/dev/null') or "pas de dépôt git dans l'archive (commit NON VÉRIFIABLE)"
    o["licences"] = sorted(str(p.relative_to(root)) for p in (list(root.glob("LICENS*")) + list(root.glob("COPYING*")) + list(root.rglob("LICENSE*"))[:15]))
    o["licences_lues"] = "NON FAIT : à lire par une personne avant toute redistribution des sources ou des flux (voir docs/PREREGISTRATION_V8.md §9)"
    return o

def checksums(cfg, out_name="provenance_checksums.json"):
    """SHA-256 de chaque fichier de results/ (hors figures), de manifest/ et de bitstreams/ : permet de prouver qu'une donnée brute n'a pas changé."""
    P = L.paths(cfg); res = {}
    for folder in (P.results, P.manifest, P.bitstreams):
        for f in sorted(folder.rglob("*")):
            if f.is_file() and "figures" not in f.parts and f.name != out_name and not f.name.startswith("raw_energy_samples"):
                res[str(f.relative_to(P.project))] = L.sha256_file(f)
    (P.results / out_name).write_text(json.dumps(res, indent=1), encoding="utf-8"); return res

def write_all(cfg, vcmrs_root=None):
    P = L.paths(cfg); m = manifest(cfg)
    if vcmrs_root:
        m["vcmrs"] = vcmrs_info(vcmrs_root)
    (P.results / "environment_manifest_v8.json").write_text(json.dumps(m, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    c = checksums(cfg); return m, c
