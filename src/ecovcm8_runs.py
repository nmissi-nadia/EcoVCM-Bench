"""ecovcm8_runs.py — étapes de la campagne V8 (baselines, VCM-RS, détection, qualité). Chaque étape écrit des JSONL (reprise automatique par clé)
et relit tout depuis le disque : une étape = un processus indépendant (voir ecovcm8_cli.py).

Principes (voir PREREGISTRATION_V8.md) :
  * AUCUN contexte CUDA dans le processus principal pendant les étapes codec (assert_no_cuda) : corrige l'origine probable de B1.
  * Chaque mesure de baseline = une FENÊTRE >= min_window_s (rejeu de la même opération k fois, énergie et durée ramenées à une opération).
  * Les répétitions sont des tâches indépendantes (clé « run_id|repK »), tirées dans un ORDRE ALÉATOIRE reproductible (graine SEED) pour ne pas
    confondre codec et dérive thermique ; la détection et le décodage d'images sont faits une seule fois par configuration.
  * Le débit principal = charge utile du flux (IVF/en-têtes retirés pour AV1) ; le conteneur est aussi enregistré. VCM-RS : tous les fichiers du flux.
"""
from __future__ import annotations
import contextlib, gc, json, math, os, random, shutil, statistics as st, sys, time
from pathlib import Path
import numpy as np
import ecovcm8_lib as L
import ecovcm8_energy as EN
import vcmrs_tools as T

EXT = {"libx264": ".h264", "libx265": ".hevc", "libvvenc": ".vvc", "libsvtav1": ".ivf"}


# ───────────────────────── garde-fous
def cuda_ctx_in_main():
    """True si le processus courant a déjà créé un contexte CUDA (torch.cuda initialisé). None si inconnu."""
    t = sys.modules.get("torch")
    if t is None:
        return False
    try:
        return bool(t.cuda.is_initialized())
    except Exception:
        return None

def assert_no_cuda(where=""):
    if cuda_ctx_in_main():
        raise RuntimeError(f"Contexte CUDA présent dans ce processus ({where}) : les mesures codec doivent précéder toute création de contexte CUDA. "
                           "Relancer cette étape dans un nouveau processus (la cellule/commande ecovcm8_cli.py ne charge jamais torch avant les étapes de détection).")

def energy_on(cfg, seq):
    en = cfg.get("ENERGY") or {}
    if not en.get("enabled", True):
        return False
    only = en.get("energy_sequences")
    return True if not only else seq in set(only)

def _append(path, rec):
    L.append_jsonl(path, rec)

def _done(path, h):
    return {r["key"] for r in L.read_jsonl(path) if r.get("exp_hash") == h and "key" in r}


# ───────────────────────── planification (ordre aléatoire reproductible)
def codec_entries(cfg):
    """Entrées de grille : {name, encoder, preset, param, values, [sequences], [tag]}. Plusieurs entrées peuvent partager un nom (presets)."""
    return list(cfg["CODECS"])

def reps_for(cfg, seq):
    r = cfg.get("REPS") or {"main": 1, "extra_reps": 0, "extra_rep_sequences": []}
    n = int(r.get("main", 1))
    if seq in set(r.get("extra_rep_sequences") or []):
        n += int(r.get("extra_reps", 0))
    return list(range(1, n + 1))

def plan_baseline_tasks(cfg, selected, enabled_names=None):
    tasks = []
    h = L.exp_hash(cfg)
    for name in selected:
        for codec in codec_entries(cfg):
            if enabled_names is not None and codec["name"] not in enabled_names:
                continue
            if codec.get("sequences") and name not in codec["sequences"]:
                continue
            for v in codec["values"]:
                rid = L.run_id(name, codec, v, cfg)
                for rep in reps_for(cfg, name):
                    tasks.append({"sequence": name, "codec": codec, "value": v, "rid": rid, "cid": L.config_id(name, codec, v), "rep": rep, "key": L.task_key(rid, rep)})
    tasks.sort(key=lambda t: t["key"])
    random.Random(int(cfg.get("SEED", 2026))).shuffle(tasks)       # ordre aléatoire, identique à chaque reprise
    return tasks


# ───────────────────────── mesure d'une commande externe, avec ou sans énergie
def _measure_cmd(cfg, probe, tracker, seq, cmd, label, state="nocuda", min_window_s=None, timeout=900):
    """Chauffe (hors énergie) puis mesure. Retourne le dict de replay_measure (énergie) ou un dict équivalent (temps seul). None si échec."""
    en = cfg.get("ENERGY") or {}
    r0 = L.run_monitored(cmd, timeout=timeout)
    if r0["returncode"] != 0:
        return None, r0
    if probe is not None and energy_on(cfg, seq):
        idle = (tracker.maybe_recheck(state) or tracker.get(state)) if tracker is not None else {}
        res = EN.replay_measure(probe, idle, lambda: L.run_monitored(cmd, timeout=timeout), r0["wall_s"],
                                float(min_window_s or en.get("min_window_s_codec", 10.0)), int(en.get("max_replays", 100)), label=label)
        res["energy_measured"] = True
        return (res if res["ok"] else None), r0
    runs = [L.run_monitored(cmd, timeout=timeout) for _ in range(int(cfg.get("TIMING_ONLY_RUNS", 3)))]
    if any(r["returncode"] != 0 for r in runs):
        return None, runs[-1]
    walls = [r["wall_s"] for r in runs]
    return {"op_wall_s": st.median(walls), "op_wall_s_min": min(walls), "op_wall_s_max": max(walls), "k_replays": len(runs), "op_cpu_s": st.mean(r["cpu_s"] for r in runs),
            "op_peak_rss_mb": max(r["peak_rss_mb"] for r in runs), "ok": True, "energy_measured": False, "window_ge_min": False, "short_window": True,
            "op_wall_s_cv_pct": (100 * st.pstdev(walls) / (sum(walls) / len(walls))) if len(walls) > 1 else None}, r0


# ───────────────────────── baselines FFmpeg : encodage
def encode_baselines(cfg, ff, selected, probe=None, tracker=None, enabled_names=None, max_tasks=None):
    assert_no_cuda("encodage baselines")
    P = L.paths(cfg); h = L.exp_hash(cfg); stage = P.results / "stage_encode.jsonl"; errs = P.results / "stage_errors.jsonl"
    done = _done(stage, h); tasks = plan_baseline_tasks(cfg, selected, enabled_names); tmpd = P.work / "_enc_tmp"; tmpd.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tasks if not (cfg["RESUME"] and t["key"] in done)]
    print(f"encodage baselines : {len(todo)} tâches à faire sur {len(tasks)} (reprise : {len(tasks) - len(todo)} déjà faites)")
    n_done = 0
    for t in todo:
        if max_tasks is not None and n_done >= max_tasks:
            break
        name, codec, v, rid, rep = t["sequence"], t["codec"], t["value"], t["rid"], t["rep"]
        L.check_memory(cfg, f"encodage {rid}")
        src, _ = L.create_source(cfg, ff, name); man = L.load_manifest(cfg, name); m0 = man.iloc[0]; n_frames = len(man)
        ext = EXT.get(codec["encoder"], ".bin"); final = P.bitstreams / f"{rid}{ext}"; tmp = tmpd / f"{rid}.rep{rep}{ext}"
        cmd = L.build_encode_cmd(cfg, ff, codec, v, src, tmp)
        res, r0 = _measure_cmd(cfg, probe, tracker, name, cmd, f"enc|{rid}|rep{rep}")
        if res is None or not tmp.exists() or tmp.stat().st_size == 0:
            _append(errs, {"stage": "encode", "run_id": rid, "rep": rep, "stderr": (r0 or {}).get("stderr", "")[-1500:], "ts": L.utc_now()}); print("✘ encodage", t["key"]); continue
        sha = L.sha256_file(tmp); deterministic = None
        if not final.exists():
            shutil.move(str(tmp), str(final))
        else:
            deterministic = (L.sha256_file(final) == sha); tmp.unlink(missing_ok=True)
        cont, payload, ivf_n = L.stream_sizes(final, codec["encoder"]); dur = n_frames / cfg["FPS"]
        rec = {"key": t["key"], "run_id": rid, "config_id": t["cid"], "rep": rep, "exp_hash": h, "sequence": name, "codec": codec["name"], "encoder": codec["encoder"],
               "family": codec.get("family", "conventional_video_codec"), "preset": codec.get("preset"), "param": codec["param"], "value": v, "tag": codec.get("tag"),
               "n_frames": n_frames, "fps": cfg["FPS"], "width": int(m0.width), "height": int(m0.height), "bitstream_path": str(final),
               "bitstream_bytes": payload, "bitstream_bytes_container": cont, "ivf_frames": ivf_n, "bits": payload * 8, "bitrate_kbps": payload * 8 / dur / 1000,
               "bitrate_kbps_container": cont * 8 / dur / 1000, "bits_per_pixel": payload * 8 / (n_frames * int(m0.width) * int(m0.height)),
               "bitstream_sha256": sha, "deterministic": deterministic,
               "enc_s": res["op_wall_s"], "enc_cpu_s": res["op_cpu_s"], "enc_peak_rss_mb": res["op_peak_rss_mb"], "enc_k_replays": res["k_replays"],
               "enc_window_ge_min": res.get("window_ge_min"), "enc_energy_measured": res.get("energy_measured"), **EN.flat("enc", {k: v_ for k, v_ in res.items() if k.startswith(("m_", "cc_", "gpu_", "idle", "cpu_", "window", "wall", "short"))}),
               "cuda_ctx_in_main": cuda_ctx_in_main(), "cmd": " ".join(map(str, cmd)), "ffmpeg": ff["version"], "ts": L.utc_now()}
        _append(stage, rec); n_done += 1
        print(f"✔ {codec['name']}/{codec.get('preset')} {name[-12:]} {codec['param']}={v} rep{rep}: {rec['bitrate_kbps']:.1f} kb/s | {res['op_wall_s']:.3f}s ×{res['k_replays']}"
              + (f" | E_net GPU {res.get('m_gpu_net_j', float('nan')):.2f} J" if res.get('m_gpu_net_j') is not None else ""))
        gc.collect()
    return n_done


# ───────────────────────── baselines FFmpeg : décodage (chronométré, sortie nulle) puis extraction PNG une seule fois
def decode_baselines(cfg, ff, probe=None, tracker=None, max_tasks=None):
    assert_no_cuda("décodage baselines")
    P = L.paths(cfg); h = L.exp_hash(cfg); stage = P.results / "stage_decode.jsonl"; errs = P.results / "stage_errors.jsonl"
    done = _done(stage, h)
    encs = [r for r in L.read_jsonl(P.results / "stage_encode.jsonl") if r.get("exp_hash") == h and r.get("encoder") != "vcmrs"]
    codecs = {}
    for c in codec_entries(cfg):
        codecs[(c["name"], str(c.get("preset")))] = c
    last = {}
    for r in encs:
        last[r["key"]] = r                                    # dernière ligne par clé (doublons éventuels)
    tasks = sorted(last.values(), key=lambda r: r["key"]); random.Random(int(cfg.get("SEED", 2026)) + 1).shuffle(tasks)
    todo = [r for r in tasks if not (cfg["RESUME"] and r["key"] in done)]
    print(f"décodage baselines : {len(todo)} tâches à faire sur {len(tasks)}")
    n_done = 0
    for r in todo:
        if max_tasks is not None and n_done >= max_tasks:
            break
        rid, rep, name = r["run_id"], r["rep"], r["sequence"]; codec = codecs.get((r["codec"], str(r["preset"])))
        bs = Path(r["bitstream_path"])
        if codec is None or not bs.exists():
            print("✘ flux ou codec introuvable", rid); continue
        L.check_memory(cfg, f"décodage {rid}")
        cmd = L.build_decode_cmd(cfg, ff, codec, bs)
        res, r0 = _measure_cmd(cfg, probe, tracker, name, cmd, f"dec|{rid}|rep{rep}")
        out = P.decoded / rid; extracted = None; n_png = len(list(out.glob("dec_*.png"))) if out.exists() else 0
        if res is not None and n_png != r["n_frames"]:
            shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
            ex = L.run_monitored(L.build_decode_cmd(cfg, ff, codec, bs, out / "dec_%05d.png"))
            n_png = len(list(out.glob("dec_*.png")))
            if ex["returncode"] != 0 or n_png != r["n_frames"]:
                res = None; r0 = ex
        if res is None:
            _append(errs, {"stage": "decode", "run_id": rid, "rep": rep, "frames": n_png, "stderr": (r0 or {}).get("stderr", "")[-1500:], "ts": L.utc_now()}); print("✘ décodage", r["key"]); continue
        _append(stage, {"key": r["key"], "run_id": rid, "rep": rep, "exp_hash": h, "dec_s": res["op_wall_s"], "dec_cpu_s": res["op_cpu_s"], "dec_peak_rss_mb": res["op_peak_rss_mb"],
                        "dec_k_replays": res["k_replays"], "dec_window_ge_min": res.get("window_ge_min"), "dec_energy_measured": res.get("energy_measured"),
                        **EN.flat("dec", {k: v_ for k, v_ in res.items() if k.startswith(("m_", "cc_", "gpu_", "idle", "cpu_", "window", "wall", "short"))}),
                        "frames_decoded": n_png, "decoded_dir": str(out), "cuda_ctx_in_main": cuda_ctx_in_main(), "ts": L.utc_now()})
        n_done += 1
        gc.collect()
    return n_done


# ───────────────────────── VCM-RS
def vcmrs_codec(level: str, qualities) -> dict:
    name = {"combined_tools": "VCMRS-combined", "inner_codec_only": "VCMRS-VTM"}.get(level)
    if name is None:
        name = "VCMRS-tool-" + level[len("tool_only_"):] if level.startswith("tool_only_") else "VCMRS-" + level.replace("_", "-")
    return {"name": name, "encoder": "vcmrs", "family": "mpeg_vcm_reference_software", "param": "quality", "values": list(qualities), "preset": level, "label": T.level_label(level)}

def _raw_yuv(cfg, ff, name):
    P = L.paths(cfg); raw = P.work / name / "source.yuv"
    if not raw.exists():
        r = L.run_monitored([ff["ffmpeg"], "-hide_banner", "-loglevel", "error", "-y", "-i", str(P.work / name / "source.y4m"), "-pix_fmt", "yuv420p", "-f", "rawvideo", str(raw)])
        if r["returncode"] != 0:
            raise RuntimeError("Y4M→YUV : " + r["stderr"])
    return raw

def _vcmrs_env(cfg, P, root, tracker, rid):
    idle = (tracker.get("nocuda") if tracker is not None else {}) or {}
    en = cfg.get("ENERGY") or {}
    return dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="ignore",
                PYTHONPATH=str(Path(__file__).resolve().parent) + os.pathsep + str(root) + os.pathsep + os.environ.get("PYTHONPATH", ""),   # src/ : sonde de composants V8
                ECOVCM_COMPONENT_LOG=str(P.results / "vcmrs_components.jsonl"), ECOVCM_SAMPLES=str(P.results / "raw_energy_samples_components.jsonl"),
                ECOVCM_GPU_SAMPLE_S=str(en.get("sample_interval", 0.1)), ECOVCM_CPU_W=str(en.get("cpu_w_per_core", 8.0)),
                ECOVCM_GPU_IDLE_W=str(idle.get("gpu_idle_w") if idle.get("gpu_idle_w") is not None else ""), ECOVCM_IDLE_ID=str(idle.get("idle_id", "")),
                ECOVCM_IDLE_STATE=str(idle.get("state", "")), ECOVCM_RUN_ID=rid)

def _archive_logs(P, wd, rid):
    dst = P.results / "logs" / rid; dst.mkdir(parents=True, exist_ok=True)
    for f in wd.glob("*.log"):
        shutil.copy2(f, dst / f.name)
    return str(dst)

def run_vcmrs(cfg, ff, root, python_exe, level, qualities, selected, choices=None, probe=None, tracker=None, timeout=3600, allow_resize=False,
              stop_on_error=True, rep=1):
    """Encode + décode VCM-RS (CLI officielle) sur la source commune. Compte TOUS les fichiers du dossier bitstream/. Aucune image n'est redimensionnée
    sans allow_resize=True. V8 : .bin et journaux archivés (bitstreams/, results/logs/) ; énergie GPU net + CPU modélisé ; reprise par clé."""
    import cv2
    assert_no_cuda("VCM-RS")
    P = L.paths(cfg); h = L.exp_hash(cfg); root = Path(root); codec = vcmrs_codec(level, qualities)
    st_enc, st_dec, errs = P.results / "stage_encode.jsonl", P.results / "stage_decode.jsonl", P.results / "stage_errors.jsonl"
    done_e, done_d = _done(st_enc, h), _done(st_dec, h)
    component_done = set()
    clog = P.results / "vcmrs_components.jsonl"
    if clog.exists():
        for line in clog.read_text(encoding="utf-8").splitlines():
            try:
                it = json.loads(line)
                if it.get("direction") in ("encode", "decode"): component_done.add((it.get("run_id"), it.get("direction")))
            except Exception:
                pass
    if level != "all_tools":
        print("Compatibilité bypass VCM-RS :", T.patch_bypass_compat(root))
    patches = T.patch_component_profiling(root); print("Instrumentation des composants VCM-RS :", patches)
    for fn in ("encoder.py", "decoder.py"):
        if not any(x.get("status") in ("patched", "already instrumented") and x["file"].endswith(fn) for x in patches):
            raise RuntimeError(f"Appel component.process() non trouvé dans {fn} : arrêt pour ne pas prétendre mesurer par composant.")
    bypass = T.level_components(root, level, (cfg.get("VCMRS") or {}).get("TOOL_PAIRS")); failures = []
    for name in selected:
        man = L.load_manifest(cfg, name); n = len(man); W, H = int(man.width.iloc[0]), int(man.height.iloc[0]); raw = _raw_yuv(cfg, ff, name)
        for q in qualities:
            rid = L.run_id(name, codec, q, cfg); key = L.task_key(rid, rep)
            if cfg["RESUME"] and key in done_e and key in done_d and (P.decoded / rid).exists() and (rid, "encode") in component_done and (rid, "decode") in component_done:
                continue
            L.check_memory(cfg, f"VCM-RS {rid}")
            wd = P.work / "vcmrs" / rid; shutil.rmtree(wd, ignore_errors=True); wd.mkdir(parents=True)
            cmd, cannot = T.encoder_cmd(python_exe, q, W, H, cfg["FPS"], n, raw, wd, bypass, choices)
            try:
                if cannot:
                    raise RuntimeError(f"composants non contournables ({cannot}) : niveau {level} impossible tel quel")
                env = _vcmrs_env(cfg, P, root, tracker, rid)
                idle = (tracker.maybe_recheck("nocuda") or tracker.get("nocuda")) if tracker is not None else {}
                with (probe.window(idle, label=f"vcmrs_enc|{rid}") if probe is not None else contextlib.nullcontext({})) as er:
                    em = L.run_monitored(cmd, timeout=timeout, cwd=root, env=env, stdout_file=wd / "encoder.stdout.log", tail=6000)
                    er["cpu_core_s"] = em["cpu_s"]
                bs_dir = wd / "bitstream"; files = [f for f in bs_dir.rglob("*") if f.is_file()]
                if em["returncode"] != 0 or not files:
                    raise RuntimeError(f"encodage VCM-RS échoué (code {em['returncode']}) : {em['stderr'][-2500:]}")
                size = sum(f.stat().st_size for f in files); dur = n / cfg["FPS"]; bits = size * 8
                bins = sorted(bs_dir.rglob("*.bin")) or files
                kept = P.bitstreams / f"{rid}.bin"; shutil.copy2(bins[0], kept)               # V8 : le .bin survit à la session (checkpoint)
                _append(st_enc, {"key": key, "run_id": rid, "config_id": L.config_id(name, codec, q), "rep": rep, "exp_hash": h, "sequence": name, "codec": codec["name"],
                                 "encoder": "vcmrs", "family": codec["family"], "preset": level, "param": "quality", "value": q, "tag": None, "n_frames": n, "fps": cfg["FPS"],
                                 "width": W, "height": H, "bitstream_path": str(kept), "bitstream_bytes": size, "bitstream_bytes_container": size, "bits": bits,
                                 "bitrate_kbps": bits / dur / 1000, "bitrate_kbps_container": bits / dur / 1000, "bits_per_pixel": bits / (n * W * H),
                                 "bitstream_sha256": L.sha256_file(kept), "enc_s": em["wall_s"], "enc_cpu_s": em["cpu_s"], "enc_peak_rss_mb": em["peak_rss_mb"], "enc_k_replays": 1,
                                 "enc_window_ge_min": bool(er.get("wall_s", 0) >= 10), "enc_energy_measured": probe is not None,
                                 **EN.flat("enc", {k: v for k, v in er.items() if k.startswith(("m_", "cc_", "gpu_", "idle", "cpu_", "window", "wall", "short"))}),
                                 "bitstream_files": [f.relative_to(wd).as_posix() for f in files], "bypass_components": bypass, "vcmrs_level": level, "level_label": codec["label"],
                                 "vcmrs_root": str(root), "cmd": " ".join(map(str, cmd)), "patches": list(T.PATCH_LOG), "cuda_ctx_in_main": cuda_ctx_in_main(), "ts": L.utc_now()})
                dec_out = wd / "decoded"; dec_out.mkdir()
                dec_bypass, dec_cannot = T.bypass_args([c for c in bypass if c.startswith("Dec")], choices or {})
                if dec_cannot:
                    raise RuntimeError(f"composants Dec non contournables en mode bypass: {dec_cannot}")
                dec_cmd = [python_exe, "-m", "vcmrs.decoder", "--InnerCodec", "VTM", "--output_dir", str(dec_out), "--output_recon_fname", "recon/{bname}",
                           "--output_video_format", "YUV", "--OutputBitDepth", "8", "--OutputChromaFormat", "420", *dec_bypass, str(bins[0])]
                with (probe.window(idle, label=f"vcmrs_dec|{rid}") if probe is not None else contextlib.nullcontext({})) as dr:
                    dm = L.run_monitored(dec_cmd, timeout=timeout, cwd=root, env=env, stdout_file=wd / "decoder.stdout.log", tail=6000)
                    if dm["returncode"] != 0:
                        raise RuntimeError(f"décodage VCM-RS YUV échoué (code {dm['returncode']}): {dm['stderr'][-2500:]}")
                    dr["cpu_core_s"] = dm["cpu_s"]
                yuvs = sorted(p for p in dec_out.rglob("*.yuv") if p.is_file())
                if not yuvs:
                    raise RuntimeError("Le décodeur VCM-RS n'a produit aucun YUV")
                expected8, expected10 = W * H * 3 // 2 * n, W * H * 3 * n; rec_yuv = yuvs[0]
                if rec_yuv.stat().st_size == expected8: pix = "yuv420p"
                elif rec_yuv.stat().st_size == expected10: pix = "yuv420p10le"
                else: raise RuntimeError(f"Taille YUV {rec_yuv.stat().st_size}; attendu {expected8} (8-bit) ou {expected10} (10-bit)")
                conv = L.run_monitored([ff["ffmpeg"], "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", pix, "-video_size", f"{W}x{H}",
                                        "-framerate", str(cfg["FPS"]), "-i", str(rec_yuv), "-frames:v", str(n), str(dec_out / "frame_%06d.png")], timeout=timeout, cwd=root, env=env,
                                       stdout_file=wd / "yuv_to_png.stdout.log", tail=3000)
                if conv["returncode"] != 0:
                    raise RuntimeError("Conversion YUV->PNG échouée: " + conv["stderr"][-1800:])
                frames = sorted(dec_out.glob("frame_*.png"))
                if len(frames) != n:
                    raise RuntimeError(f"{len(frames)} images reconstruites, attendu {n}")
                target = P.decoded / rid; shutil.rmtree(target, ignore_errors=True); target.mkdir(parents=True); resized = False
                for i, f in enumerate(frames, 1):
                    im = cv2.imread(str(f))
                    if im is None:
                        raise RuntimeError(f"image illisible {f}")
                    if im.shape[1] != W or im.shape[0] != H:
                        if not allow_resize:
                            raise RuntimeError(f"dimensions {im.shape[1]}x{im.shape[0]} != {W}x{H}")
                        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC); resized = True
                    cv2.imwrite(str(target / f"dec_{i:05d}.png"), im)
                _append(st_dec, {"key": key, "run_id": rid, "rep": rep, "exp_hash": h, "dec_s": dm["wall_s"], "dec_cpu_s": dm["cpu_s"], "dec_peak_rss_mb": dm["peak_rss_mb"], "dec_k_replays": 1,
                                 "dec_window_ge_min": bool(dr.get("wall_s", 0) >= 10), "dec_energy_measured": probe is not None,
                                 **EN.flat("dec", {k: v for k, v in dr.items() if k.startswith(("m_", "cc_", "gpu_", "idle", "cpu_", "window", "wall", "short"))}),
                                 "frames_decoded": len(frames), "decoded_dir": str(target), "decoded_yuv_format": pix, "resized_after_decode": resized,
                                 "cuda_ctx_in_main": cuda_ctx_in_main(), "ts": L.utc_now()})
                _archive_logs(P, wd, rid)
                print(f"✔ {codec['name']} q={q} {name[-12:]} : {bits / dur / 1000:.1f} kb/s | enc {em['wall_s']:.1f}s dec {dm['wall_s']:.1f}s")
            except Exception as e:
                failures.append((rid, str(e))); _archive_logs(P, wd, rid) if wd.exists() else None
                _append(errs, {"stage": "vcmrs", "run_id": rid, "level": level, "error": str(e)[:3500], "ts": L.utc_now()})
                print("✘ ÉCHEC", rid, "\n", str(e)[-1800:])
                if stop_on_error:
                    return failures
    return failures

def repeat_vcmrs(cfg, ff, root, python_exe, level, quality, sequence, reps=(2, 3), choices=None, timeout=3600, probe=None, tracker=None):
    """Répétitions indépendantes (processus distincts) de VCM-RS : durée, énergie, taille du flux (contrôle de déterminisme). N'écrit que
    stage_timing_repeat.jsonl ; ne touche ni aux flux de référence ni aux résultats de précision."""
    assert_no_cuda("répétitions VCM-RS")
    P = L.paths(cfg); h = L.exp_hash(cfg); root = Path(root); codec = vcmrs_codec(level, [quality])
    man = L.load_manifest(cfg, sequence); n = len(man); W, H = int(man.width.iloc[0]), int(man.height.iloc[0]); raw = _raw_yuv(cfg, ff, sequence)
    bypass = T.level_components(root, level, (cfg.get("VCMRS") or {}).get("TOOL_PAIRS"))
    out = P.results / "stage_timing_repeat.jsonl"; done = _done(out, h)
    rid0 = L.run_id(sequence, codec, quality, cfg)
    for rep in reps:
        key = L.task_key(rid0, rep)
        if cfg["RESUME"] and key in done:
            continue
        wd = P.work / "vcmrs_rep" / f"{rid0}_rep{rep}"; shutil.rmtree(wd, ignore_errors=True); wd.mkdir(parents=True)
        try:
            cmd, cannot = T.encoder_cmd(python_exe, quality, W, H, cfg["FPS"], n, raw, wd, bypass, choices)
            if cannot:
                raise RuntimeError(f"composants non contournables : {cannot}")
            env = _vcmrs_env(cfg, P, root, tracker, rid0 + f"__rep{rep}"); env["ECOVCM_COMPONENT_LOG"] = str(P.work / "timing_repeat_components.jsonl")
            idle = (tracker.maybe_recheck("nocuda") or tracker.get("nocuda")) if tracker is not None else {}
            with (probe.window(idle, label=f"vcmrs_rep_enc|{rid0}|rep{rep}") if probe is not None else contextlib.nullcontext({})) as er_e:
                em = L.run_monitored(cmd, timeout=timeout, cwd=root, env=env, stdout_file=wd / "encoder.stdout.log", tail=3000); er_e["cpu_core_s"] = em["cpu_s"]
            files = [f for f in (wd / "bitstream").rglob("*") if f.is_file()]
            if em["returncode"] != 0 or not files:
                raise RuntimeError(f"encodage échoué : {em['stderr'][-800:]}")
            bins = sorted((wd / "bitstream").rglob("*.bin")) or files
            dec_out = wd / "decoded"; dec_out.mkdir()
            dec_bypass, _ = T.bypass_args([c for c in bypass if c.startswith("Dec")], choices or {})
            dec_cmd = [python_exe, "-m", "vcmrs.decoder", "--InnerCodec", "VTM", "--output_dir", str(dec_out), "--output_recon_fname", "recon/{bname}",
                       "--output_video_format", "YUV", "--OutputBitDepth", "8", "--OutputChromaFormat", "420", *dec_bypass, str(bins[0])]
            with (probe.window(idle, label=f"vcmrs_rep_dec|{rid0}|rep{rep}") if probe is not None else contextlib.nullcontext({})) as er_d:
                dm = L.run_monitored(dec_cmd, timeout=timeout, cwd=root, env=env, stdout_file=wd / "decoder.stdout.log", tail=3000); er_d["cpu_core_s"] = dm["cpu_s"]
            if dm["returncode"] != 0:
                raise RuntimeError(f"décodage échoué : {dm['stderr'][-800:]}")
            ref = P.bitstreams / f"{rid0}.bin"
            _append(out, {"key": key, "run_id": rid0, "rep": rep, "exp_hash": h, "sequence": sequence, "codec": codec["name"], "level": level, "quality": quality,
                          "bitstream_bytes": sum(f.stat().st_size for f in files), "bitstream_sha256": L.sha256_file(bins[0]),
                          "deterministic": (L.sha256_file(ref) == L.sha256_file(bins[0])) if ref.exists() else None,
                          "enc_s": em["wall_s"], "enc_cpu_s": em["cpu_s"], "dec_s": dm["wall_s"], "dec_cpu_s": dm["cpu_s"],
                          **EN.flat("enc", {k: v for k, v in er_e.items() if k.startswith(("m_", "cc_", "gpu_", "idle", "cpu_", "window", "wall", "short"))}),
                          **EN.flat("dec", {k: v for k, v in er_d.items() if k.startswith(("m_", "cc_", "gpu_", "idle", "cpu_", "window", "wall", "short"))}),
                          "cuda_ctx_in_main": cuda_ctx_in_main(), "ts": L.utc_now()})
            _archive_logs(P, wd, f"{rid0}__rep{rep}")
            print(f"  répétition {rep} {codec['name']} q={quality} {sequence[-14:]}: enc {em['wall_s']:.1f}s dec {dm['wall_s']:.1f}s")
        except Exception as e:
            L.append_jsonl(P.results / "stage_errors.jsonl", {"stage": "vcmrs_repeat", "run_id": rid0, "rep": rep, "error": str(e)[:1500], "ts": L.utc_now()})
            print("  ✘ répétition", key, "→", str(e)[:300])
        finally:
            shutil.rmtree(wd, ignore_errors=True)


# ───────────────────────── détection (processus dédié : crée le contexte CUDA) et qualité
def _proc_cpu_s():
    return time.process_time()

def run_references(cfg, ff, selected):
    """Détection sur les images d'origine (PNG redimensionnés) et sur la source commune yuv420p : références de précision. Sans énergie."""
    P = L.paths(cfg); det = L.get_detector(cfg); sig = det.info["signature"]; h = L.exp_hash(cfg)
    stage = P.results / "stage_reference.jsonl"; done = _done(stage, h)
    for name in selected:
        L.check_memory(cfg, f"références {name}")
        man = L.load_manifest(cfg, name); fids = [int(x) for x in man.frame_id]; src, refdir = L.create_source(cfg, ff, name)
        for kind, files in (("original_png", list(man.work_path)), ("source_yuv", sorted(refdir.glob("ref_*.png")))):
            key = f"ref|{name}|{kind}|{sig}|{h}"
            if cfg["RESUME"] and key in done:
                continue
            with L.InProcMonitor() as mon:
                preds, times, spd = L.detect_files(det, files)
            ev = L.eval_run(cfg, name, fids, preds, with_source_pseudo=False)
            L.save_detections(cfg, f"ref_{kind}_{name}", fids, preds)
            _append(stage, {"key": key, "kind": kind, "sequence": name, "exp_hash": h, "det_sig": sig, "n_frames": len(man), "inf_s": float(sum(times)),
                            "inf_ms_per_frame": 1000 * sum(times) / len(times), "inf_model_ms": spd["inference"], "cpu_util_pct": mon.result["cpu_util_pct"],
                            "peak_rss_mb": mon.result["peak_rss_mb"], **ev, "metric": "AP50-VisDrone-approx (classes mappables)", "ts": L.utc_now()})
            print(f"{name[-14:]} {kind:12} AP50={ev['ap50_gt']:.3f}")
        gc.collect()

def detect_all(cfg, probe=None, tracker=None, max_tasks=None):
    """Détection de toutes les reconstructions (une fois par configuration). L'énergie d'inférence est mesurée par rejeu (fenêtre >= min_window_s_detect),
    avec le repos de l'état « cuda » (détecteur chargé)."""
    P = L.paths(cfg); h = L.exp_hash(cfg); det = L.get_detector(cfg); sig = det.info["signature"]; en = cfg.get("ENERGY") or {}
    decs = {}
    for r in L.read_jsonl(P.results / "stage_decode.jsonl"):
        if r.get("exp_hash") == h and r.get("decoded_dir"):
            decs[r["run_id"]] = r
    stage = P.results / "stage_detect.jsonl"; done = {r["run_id"] for r in L.read_jsonl(stage) if r.get("exp_hash") == h and r.get("det_sig") == sig}
    todo = [rid for rid in sorted(decs) if not (cfg["RESUME"] and rid in done)]
    print(f"détection : {len(todo)} configurations à traiter sur {len(decs)}"); n_done = 0
    for rid in todo:
        if max_tasks is not None and n_done >= max_tasks:
            break
        d = decs[rid]; seq = rid.split("__")[0]; man = L.load_manifest(cfg, seq); L.check_memory(cfg, f"détection {rid}")
        files = sorted(Path(d["decoded_dir"]).glob("dec_*.png"))
        if len(files) != len(man):
            print("✘ images incohérentes", rid); continue
        with L.InProcMonitor() as mon:
            preds, times, spd = L.detect_files(det, files)
        er = {}
        if probe is not None and energy_on(cfg, seq):
            idle = (tracker.maybe_recheck("cuda") or tracker.get("cuda")) if tracker is not None else {}
            def op():
                t0 = time.perf_counter(); c0 = _proc_cpu_s(); L.detect_files(det, files)
                return {"wall_s": time.perf_counter() - t0, "cpu_s": _proc_cpu_s() - c0, "returncode": 0, "peak_rss_mb": 0.0}
            er = EN.replay_measure(probe, idle, op, float(sum(times)), float(en.get("min_window_s_detect", 5.0)), int(en.get("max_replays", 100)), label=f"inf|{rid}")
            er["energy_measured"] = True
        fids = [int(x) for x in man.frame_id]; ev = L.eval_run(cfg, seq, fids, preds, with_source_pseudo=True); L.save_detections(cfg, rid, fids, preds)
        _append(stage, {"key": rid, "run_id": rid, "exp_hash": h, "det_sig": sig, "backend": det.backend, "device": det.device, "inf_s": float(sum(times)),
                        "inf_ms_per_frame": 1000 * sum(times) / len(times), "inf_model_ms": spd["inference"], "inf_cpu_util_pct": mon.result["cpu_util_pct"],
                        "inf_peak_rss_mb": mon.result["peak_rss_mb"], "inf_k_replays": er.get("k_replays"), "inf_window_ge_min": er.get("window_ge_min"),
                        "inf_energy_measured": er.get("energy_measured", False),
                        **EN.flat("inf", {k: v for k, v in er.items() if k.startswith(("m_", "cc_", "gpu_", "idle", "cpu_", "window", "wall", "short"))}), **ev,
                        "cuda_ctx_in_main": cuda_ctx_in_main(), "metric": "AP50-VisDrone-approx (classes mappables)", "ts": L.utc_now()})
        n_done += 1; gc.collect()
    return n_done

def quality_all(cfg):
    P = L.paths(cfg); h = L.exp_hash(cfg); stage = P.results / "stage_quality.jsonl"; done = {r["run_id"] for r in L.read_jsonl(stage) if r.get("exp_hash") == h}
    seen = set()
    for r in L.read_jsonl(P.results / "stage_decode.jsonl"):
        rid = r["run_id"]
        if r.get("exp_hash") != h or rid in done or rid in seen or not r.get("decoded_dir"):
            continue
        seq = rid.split("__")[0]; refs = sorted((P.work / seq / "ref_frames").glob("ref_*.png")); decs = sorted(Path(r["decoded_dir"]).glob("dec_*.png"))
        if not decs or len(refs) != len(decs):
            continue
        q = [L.frame_quality(a, b) for a, b in zip(refs, decs)]; ps = [x[0] for x in q if x[0] is not None]; ss = [x[1] for x in q if x[1] is not None]
        _append(stage, {"key": rid, "run_id": rid, "exp_hash": h, "psnr_y_db": float(np.mean(ps)) if ps else None, "psnr_y_min_db": float(np.min(ps)) if ps else None,
                        "ssim_y": float(np.mean(ss)) if ss else None, "ts": L.utc_now()}); seen.add(rid)
