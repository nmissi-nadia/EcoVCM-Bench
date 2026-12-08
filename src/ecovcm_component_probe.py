"""ecovcm_component_probe.py (V8) — profilage synchronisé aux appels internes de VCM-RS (importé par le code VCM-RS instrumenté, dans son propre processus).
Le nom du module est conservé (V7) car vcmrs_tools.patch_component_profiling insère « import ecovcm_component_probe ».
V8 : GPU net MESURÉ (compteur NVML, repos de l'état courant lu dans l'environnement), CPU MODÉLISÉ (secondes-CPU du composant × W/cœur) ; plus de CodeCarbon.
Variables d'environnement lues : ECOVCM_COMPONENT_LOG, ECOVCM_SAMPLES, ECOVCM_GPU_SAMPLE_S, ECOVCM_CPU_W, ECOVCM_GPU_IDLE_W, ECOVCM_IDLE_ID, ECOVCM_IDLE_STATE, ECOVCM_RUN_ID."""
import json, os, resource, time
from contextlib import contextmanager
from pathlib import Path
import ecovcm8_energy as EN

_PROBE = {"obj": None}

def _envfloat(k):
    try:
        v = os.environ.get(k)
        return float(v) if v not in (None, "", "None") else None
    except Exception:
        return None

def _cpu_s():
    a = resource.getrusage(resource.RUSAGE_SELF); b = resource.getrusage(resource.RUSAGE_CHILDREN)
    return a.ru_utime + a.ru_stime + b.ru_utime + b.ru_stime

def _probe():
    if _PROBE["obj"] is None:
        _PROBE["obj"] = EN.EnergyProbe(sample_interval=float(os.environ.get("ECOVCM_GPU_SAMPLE_S", "0.1")), cpu_w_per_core=_envfloat("ECOVCM_CPU_W") or 8.0,
                                       use_codecarbon=False, samples_path=os.environ.get("ECOVCM_SAMPLES"))
    return _PROBE["obj"]

@contextmanager
def profile(component, direction):
    probe = _probe()
    idle = {"gpu_idle_w": _envfloat("ECOVCM_GPU_IDLE_W"), "idle_id": os.environ.get("ECOVCM_IDLE_ID") or None, "state": os.environ.get("ECOVCM_IDLE_STATE") or None}
    t0 = time.perf_counter(); c0 = _cpu_s(); rec = {}
    try:
        with probe.window(idle, label=f"comp|{component}|{direction}") as rec:
            yield
            rec["cpu_core_s"] = _cpu_s() - c0               # lu AVANT la fermeture de la fenêtre : alimente le modèle CPU
    finally:
        rec["component"] = str(component); rec["direction"] = str(direction)
        rec["run_id"] = os.environ.get("ECOVCM_RUN_ID", "unknown")
        rec["scope_note"] = "GPU net MESURÉ (carte entière, repos de l'état) ; CPU MODÉLISÉ (s-CPU × W/cœur) ; fenêtre autour de l'appel du composant"
        rec["component_wall_s"] = time.perf_counter() - t0
        rec["component_cpu_core_s"] = _cpu_s() - c0
        rec["ts_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        target = os.environ.get("ECOVCM_COMPONENT_LOG")
        if target:
            p = Path(target); p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
