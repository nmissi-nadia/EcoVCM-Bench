"""ecovcm8_energy.py — mesure d'énergie V8 (corrige B1 : décalage d'état de puissance GPU, fenêtres trop courtes, CPU estimé aveugle).

CE QUI EST MESURÉ, MODÉLISÉ, ESTIMÉ (à reprendre mot pour mot dans l'article) :
  * GPU  : MESURÉ par le compteur d'énergie NVML de la carte entière (pas du système). Énergie nette = brute − P_repos(état) × durée.
  * CPU  : MODÉLISÉ = secondes-CPU MESURÉES (user+system des processus du stage, getrusage) × puissance par cœur (paramètre, 8 W par défaut
           comme CodeCarbon sous Colab ; sensibilité ×0,5 et ×1,5). Si RAPL est lisible (seconde plateforme), l'énergie CPU RAPL MESURÉE est utilisée à la place.
  * RAM  : non incluse dans l'énergie principale (CodeCarbon la modélise par une constante ; part dans l'énergie nette V7 : encodage médiane 3,7 %, décodage 12 %, détection 0,7 %). Limite à déclarer.
  * Somme: m_total_j = GPU net mesuré + CPU modélisé (ou RAPL) = ESTIMATION ; aucune énergie totale mesurée n'existe sous Colab.
Les champs CodeCarbon V7 (cc_*) sont conservés en option pour comparaison avec V7, mais ne servent plus à conclure.

PRINCIPES V8 CONTRE B1 :
  1. Le repos est mesuré PAR ÉTAT du GPU ("nocuda" : aucun contexte CUDA dans le processus principal ; "cuda" : détecteur chargé), jamais une seule fois.
  2. Les stages codec (CPU) sont mesurés AVANT toute création de contexte CUDA dans le processus principal ; le repos est re-mesuré régulièrement (dérive).
  3. Chaque fenêtre enregistre l'état de performance NVML (P-state), l'horloge SM et l'utilisation : le décalage est visible dans les données.
  4. Fenêtres >= min_window_s par REJEU de la même opération k fois (énergie et durée divisées par k), pour dépasser la résolution du compteur.
  5. Les échantillons NVML bruts sont archivés (raw_energy_samples.jsonl) : les valeurs nettes peuvent être recalculées avec un autre repos.
"""
from __future__ import annotations
import glob, json, math, os, threading, time
from contextlib import contextmanager
from pathlib import Path

_CC = {"obj": None}


class _Carbon:
    """CodeCarbon (optionnel, conservé pour la continuité avec V7). Une seule instance par processus."""
    def __init__(self, interval=1.0, country="FRA", force_cpu_power=None):
        self.ok, self.err, self.info, self._n = False, None, {}, 0
        self.forced = (float(force_cpu_power) if force_cpu_power else None)   # V10 : puissance CPU IMPOSÉE (W) ; None = mode cpu_load de CodeCarbon (V7)
        self._lock = threading.Lock()
        try:
            import logging
            logging.getLogger("codecarbon").setLevel(logging.CRITICAL)
            import codecarbon
            from codecarbon import OfflineEmissionsTracker
            kw = dict(country_iso_code=country, save_to_file=False, measure_power_secs=interval, tracking_mode="machine", log_level="critical", allow_multiple_runs=True)
            if self.forced:
                kw["force_cpu_power"] = self.forced                      # CodeCarbon : CPU = puissance imposée × durée (pas de lecture de charge)
            self.tracker = OfflineEmissionsTracker(**kw)
            self.tracker.start(); time.sleep(0.3)
            hw = {type(h).__name__: h for h in getattr(self.tracker, "_hardware", [])}
            cpu = hw.get("CPU")
            self.info = {"codecarbon_version": codecarbon.__version__, "cpu_tracking_mode": getattr(cpu, "_mode", None), "cpu_tdp_w": getattr(cpu, "_tdp", None),
                         "gpu_tracked": "GPU" in hw, "ram_tracked": "RAM" in hw, "tracking_mode": "machine",
                         "force_cpu_power_w": self.forced, "measure_power_secs": interval}
            self.ok = True
        except Exception as e:
            self.err = repr(e)[:300]

    def begin(self):
        if not self.ok:
            return None
        with self._lock:
            self._n += 1; name = f"w{self._n}"
        try:
            self.tracker.start_task(name); return name
        except Exception:
            return None

    def end(self, name, wall, idle_w):
        if name is None:
            return {"cc_status": "UNAVAILABLE"}
        try:
            r = self.tracker.stop_task(name)
        except Exception as e:
            return {"cc_status": "ERROR " + repr(e)[:80]}
        J = 3.6e6
        cpu, gpu, ram = (float(getattr(r, k, 0) or 0) * J for k in ("cpu_energy", "gpu_energy", "ram_energy"))
        iw = idle_w or {}
        net = lambda v, k: max(0.0, v - float(iw.get(k, 0.0)) * wall)
        out = {"cc_cpu_j": cpu, "cc_gpu_j": gpu, "cc_ram_j": ram, "cc_total_j": cpu + gpu + ram,
               "cc_cpu_net_j": net(cpu, "cpu"), "cc_gpu_net_j": net(gpu, "gpu"), "cc_ram_net_j": net(ram, "ram")}
        if self.forced:
            # Puissance CPU imposée : le repos CPU mesuré dans le même régime vaut exactement cette puissance, donc « brut − repos » = 0 par construction.
            # On garde donc l'énergie CPU BRUTE (puissance imposée × durée) ; idem pour la RAM (constante du modèle). Seul le GPU (NVML) est net du repos de son état.
            out["cc_cpu_net_j"] = cpu; out["cc_ram_net_j"] = ram
            out["cc_status"] = f"CODECARBON_SECONDARY(CPU power imposed {self.forced:g} W x wall time = ESTIMATE; GPU = NVML net of idle of same state; not used for conclusions)"
        else:
            out["cc_status"] = "CODECARBON_SECONDARY(cpu_load estimate; not used for conclusions)"
        out["cc_total_net_j"] = out["cc_cpu_net_j"] + out["cc_gpu_net_j"] + out["cc_ram_net_j"]
        return out


def get_carbon(country="FRA", interval=1.0, force_cpu_power=None):
    if _CC["obj"] is None:
        _CC["obj"] = _Carbon(interval, country, force_cpu_power)
    return _CC["obj"]


class EnergyProbe:
    """Sonde d'énergie V8. use_codecarbon=False dans les sous-processus (VCM-RS) pour éviter toute dépendance et tout surcoût."""
    def __init__(self, sample_interval: float = 0.1, cpu_w_per_core: float = 8.0, use_codecarbon: bool = False,
                 samples_path=None, rapl_glob: str = "/sys/class/powercap/intel-rapl:[0-9]*", codecarbon_cpu_w: float | None = None, codecarbon_interval: float = 1.0):
        self.interval = float(sample_interval); self.cpu_w = float(cpu_w_per_core)
        self.pynvml = None; self.handle = None; self.gpu_name = None
        self.has_gpu_counter = False; self.has_gpu_power = False; self.gpu_error = None
        self.has_pstate = False; self.has_clock = False
        self.rapl = []; self.rapl_error = None
        self.samples_path = Path(samples_path) if samples_path else None
        self._wn = 0
        self._init_nvml(); self._init_rapl(rapl_glob)
        self.cc = get_carbon(interval=codecarbon_interval, force_cpu_power=codecarbon_cpu_w) if use_codecarbon else None

    # ── initialisation
    def _init_nvml(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            self.pynvml, self.handle = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(self.handle)
            self.gpu_name = name.decode() if isinstance(name, bytes) else str(name)
            for attr, fn in (("has_gpu_counter", lambda: pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)),
                             ("has_gpu_power", lambda: pynvml.nvmlDeviceGetPowerUsage(self.handle)),
                             ("has_pstate", lambda: pynvml.nvmlDeviceGetPerformanceState(self.handle)),
                             ("has_clock", lambda: pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM))):
                try:
                    fn(); setattr(self, attr, True)
                except Exception as e:
                    self.gpu_error = ((self.gpu_error or "") + f" | {attr} indisponible : {e}")[:400]
        except Exception as e:
            self.gpu_error = f"NVML indisponible : {e}"

    def _init_rapl(self, pattern):
        zones = sorted(glob.glob(pattern))
        if not zones:
            self.rapl_error = "interface powercap absente (fréquent dans une VM)"; return
        for z in zones:
            try:
                e = Path(z) / "energy_uj"; int(e.read_text())
                self.rapl.append((str(e), int((Path(z) / "max_energy_range_uj").read_text())))
            except Exception as ex:
                self.rapl_error = f"zone {Path(z).name} illisible : {ex}"
        if not self.rapl and not self.rapl_error:
            self.rapl_error = "aucune zone lisible"

    # ── lectures instantanées
    def gpu_counter_j(self):
        if not self.has_gpu_counter: return None
        try: return self.pynvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000.0
        except Exception: return None

    def gpu_power_w(self):
        if not self.has_gpu_power: return None
        try: return self.pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
        except Exception: return None

    def gpu_pstate(self):
        if not self.has_pstate: return None
        try: return int(self.pynvml.nvmlDeviceGetPerformanceState(self.handle))
        except Exception: return None

    def gpu_sm_clock(self):
        if not self.has_clock: return None
        try: return int(self.pynvml.nvmlDeviceGetClockInfo(self.handle, self.pynvml.NVML_CLOCK_SM))
        except Exception: return None

    def _rapl_read(self):
        if not self.rapl: return None
        try: return [int(Path(p).read_text()) for p, _ in self.rapl]
        except Exception: return None

    def _rapl_delta_j(self, a, b):
        if a is None or b is None: return None
        return sum((y - x) % rng for (x, y, (_, rng)) in zip(a, b, self.rapl)) / 1e6

    def capabilities(self) -> dict:
        cc = {"enabled": False}
        if self.cc is not None:
            cc = dict(self.cc.info, enabled=True, available=self.cc.ok, error=self.cc.err)
        return {"gpu": self.gpu_name, "gpu_energy_counter": self.has_gpu_counter, "gpu_power_sampling": self.has_gpu_power,
                "gpu_pstate_readable": self.has_pstate, "gpu_clock_readable": self.has_clock, "gpu_note": self.gpu_error,
                "cpu_rapl_readable": bool(self.rapl), "cpu_note": self.rapl_error, "cpu_model_w_per_core": self.cpu_w,
                "scope_gpu": "carte GPU uniquement (pas le système)",
                "scope_cpu": "RAPL MESURÉ si lisible, sinon MODÈLE secondes-CPU × W/cœur", "codecarbon": cc}

    # ── fenêtre de mesure
    @contextmanager
    def window(self, idle: dict | None = None, label: str = ""):
        """with probe.window(idle, label) as rec: ... ; dans le bloc, renseigner rec['cpu_core_s'] (secondes-CPU de l'opération) pour le modèle CPU."""
        rec: dict = {}
        samples, stop = [], threading.Event()
        t_ref = time.perf_counter()

        def loop():
            while not stop.is_set():
                w = self.gpu_power_w()
                if w is not None:
                    u = mu = clk = None
                    try:
                        r = self.pynvml.nvmlDeviceGetUtilizationRates(self.handle); u, mu = float(r.gpu), float(r.memory)
                    except Exception:
                        pass
                    clk = self.gpu_sm_clock()
                    samples.append((time.perf_counter() - t_ref, w, u, clk))
                time.sleep(self.interval)
        th = None
        if self.has_gpu_power:
            th = threading.Thread(target=loop, daemon=True); th.start()
        cc_h = self.cc.begin() if self.cc is not None else None
        ps0 = self.gpu_pstate(); t0 = time.perf_counter(); g0 = self.gpu_counter_j(); r0 = self._rapl_read()
        try:
            yield rec
        finally:
            wall = time.perf_counter() - t0; g1 = self.gpu_counter_j(); r1 = self._rapl_read(); ps1 = self.gpu_pstate()
            stop.set()
            if th: th.join()
            self._wn += 1; rec["window_id"] = f"{label or 'w'}#{self._wn}@{int(time.time())}"
            self._fill(rec, wall, g0, g1, r0, r1, samples, idle or {}, ps0, ps1)
            if self.cc is not None:
                rec.update(self.cc.end(cc_h, wall, (idle or {}).get("cc_idle_w")))
            self._sink(rec, samples)

    def _fill(self, rec, wall, g0, g1, r0, r1, samples, idle, ps0, ps1):
        raw = (g1 - g0) if (g0 is not None and g1 is not None) else None
        sampled = None
        if len(samples) >= 2:
            sampled = sum((samples[i + 1][0] - samples[i][0]) * (samples[i + 1][1] + samples[i][1]) / 2 for i in range(len(samples) - 1))
        us = [s[2] for s in samples if s[2] is not None]; cl = [s[3] for s in samples if s[3] is not None]; pw = [s[1] for s in samples]
        cpu_raw = self._rapl_delta_j(r0, r1)
        gi = idle.get("gpu_idle_w")
        gpu_net = None if raw is None else (max(0.0, raw - gi * wall) if gi is not None else None)
        cpu_s = rec.get("cpu_core_s")
        cpu_model = None if cpu_s is None else cpu_s * self.cpu_w
        ci = idle.get("cpu_idle_w")
        cpu_rapl_net = None if cpu_raw is None else (max(0.0, cpu_raw - ci * wall) if ci is not None else None)
        cpu_used = cpu_rapl_net if cpu_rapl_net is not None else cpu_model
        parts = [x for x in (gpu_net, cpu_used) if x is not None]
        status = []
        status.append("GPU_MEASURED_NET" if gpu_net is not None else ("GPU_RAW_ONLY_NO_IDLE" if raw is not None else "GPU_UNMEASURED"))
        status.append("CPU_RAPL_MEASURED" if cpu_rapl_net is not None else ("CPU_MODELLED" if cpu_model is not None else "CPU_UNMEASURED"))
        rec.update({"wall_s": wall, "gpu_energy_raw_j": raw, "gpu_energy_sampled_j": sampled,
                    "gpu_mean_w": (sampled / wall) if (sampled is not None and wall > 0) else ((raw / wall) if (raw is not None and wall > 0) else None),
                    "gpu_power_min_w": min(pw) if pw else None, "gpu_power_max_w": max(pw) if pw else None,
                    "gpu_samples": len(samples), "gpu_util_mean_pct": (sum(us) / len(us)) if us else None, "gpu_util_max_pct": max(us) if us else None,
                    "gpu_sm_clock_mean_mhz": (sum(cl) / len(cl)) if cl else None, "gpu_pstate_start": ps0, "gpu_pstate_end": ps1,
                    "idle_id": idle.get("idle_id"), "idle_state": idle.get("state"), "idle_gpu_w": gi,
                    "cpu_w_per_core": self.cpu_w, "cpu_energy_rapl_raw_j": cpu_raw,
                    "m_gpu_gross_j": raw, "m_gpu_net_j": gpu_net, "m_cpu_model_j": cpu_model,
                    "m_cpu_model_lo_j": None if cpu_s is None else cpu_s * self.cpu_w * 0.5,
                    "m_cpu_model_hi_j": None if cpu_s is None else cpu_s * self.cpu_w * 1.5,
                    "m_cpu_rapl_net_j": cpu_rapl_net, "m_total_j": (sum(parts) if parts else None),
                    "m_total_lo_j": None if (gpu_net is None and cpu_model is None) else (gpu_net or 0) + (cpu_rapl_net if cpu_rapl_net is not None else (cpu_s or 0) * self.cpu_w * 0.5),
                    "m_total_hi_j": None if (gpu_net is None and cpu_model is None) else (gpu_net or 0) + (cpu_rapl_net if cpu_rapl_net is not None else (cpu_s or 0) * self.cpu_w * 1.5),
                    "m_status": "+".join(status), "short_window": wall < 1.0})

    def _sink(self, rec, samples):
        """Archive les échantillons NVML bruts de la fenêtre (audit et recalcul avec un autre repos)."""
        if self.samples_path is None or not samples:
            return
        try:
            with open(self.samples_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"window_id": rec["window_id"], "wall_s": rec["wall_s"], "cols": ["t_s", "power_w", "util_pct", "sm_mhz"],
                                    "samples": [[round(a, 4), b, c, d] for a, b, c, d in samples]}) + "\n")
        except Exception:
            pass

    # ── repos par état
    def measure_idle(self, seconds: float = 30.0, state: str = "nocuda", idle_id: str | None = None) -> dict:
        """Puissance au repos (W) dans un ÉTAT donné du GPU. À appeler : (1) avant tout contexte CUDA ("nocuda"), (2) après chargement du
        détecteur ("cuda"), (3) régulièrement pour suivre la dérive. Aucune autre charge ne doit tourner."""
        with self.window(None, label=f"idle_{state}") as r:
            time.sleep(seconds)
        out = {"idle_id": idle_id or f"idle_{state}_{int(time.time())}", "state": state, "idle_seconds": r["wall_s"], "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "gpu_idle_w": (r["gpu_energy_raw_j"] / r["wall_s"]) if r.get("gpu_energy_raw_j") is not None else None,
               "gpu_idle_w_sampled_mean": r.get("gpu_mean_w"), "gpu_pstate": r.get("gpu_pstate_end"), "gpu_sm_clock_mean_mhz": r.get("gpu_sm_clock_mean_mhz"),
               "gpu_util_mean_pct": r.get("gpu_util_mean_pct"),
               "cpu_idle_w": (r["cpu_energy_rapl_raw_j"] / r["wall_s"]) if r.get("cpu_energy_rapl_raw_j") is not None else None}
        if self.cc is not None:
            out["cc_idle_w"] = {k: r[f"cc_{k}_j"] / r["wall_s"] for k in ("cpu", "gpu", "ram") if r.get(f"cc_{k}_j") is not None and r["wall_s"] > 0}
        return out


class IdleTracker:
    """Garde les mesures de repos par état et en re-mesure à intervalle régulier (dérive thermique / d'état)."""
    def __init__(self, probe, log_path, seconds=30.0, recheck_seconds=10.0, recheck_every_s=600.0):
        self.probe, self.log_path = probe, Path(log_path)
        self.seconds, self.recheck_seconds, self.every = seconds, recheck_seconds, recheck_every_s
        self.last, self._t = {}, {}

    def measure(self, state, recheck=False):
        idle = self.probe.measure_idle(self.recheck_seconds if recheck else self.seconds, state=state)
        idle["recheck"] = bool(recheck)
        self.last[state] = idle; self._t[state] = time.time()
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(idle, default=str) + "\n")
        return idle

    def get(self, state):
        if state not in self.last:
            return self.measure(state)
        return self.last[state]

    def maybe_recheck(self, state):
        """À appeler entre deux tâches : re-mesure si le dernier repos de cet état date de plus de recheck_every_s."""
        if state in self._t and time.time() - self._t[state] >= self.every:
            return self.measure(state, recheck=True)
        return self.last.get(state)


def replay_measure(probe, idle, op, t_est, min_window_s=10.0, max_k=100, label=""):
    """Rejoue op() dans UNE fenêtre d'énergie jusqu'à atteindre min_window_s (ou max_k rejeux) et divise par le nombre de rejeux n.
    op() -> dict avec au moins wall_s, cpu_s, returncode (ex. run_monitored). Retourne un dict :
      k_replays, op_wall_s (médiane des durées individuelles), op_wall_s_all (min/médiane/max/cv), op_cpu_s (moyenne), et tous les champs d'énergie de la fenêtre
      ramenés à UNE opération (champs *_j et wall_s divisés par k), window_wall_s (durée totale), ok (aucun échec)."""
    import statistics as st
    k = int(min(max_k, max(1, math.ceil(float(min_window_s) / max(float(t_est), 1e-3)))))
    res = []
    with probe.window(idle, label=label) as rec:
        t_start = time.perf_counter()
        while True:                                   # adaptatif : on s'arrête quand la FENÊTRE atteint min_window_s (k planifié = simple estimation initiale)
            r = op(); res.append(r)
            if r.get("returncode", 0) != 0 or len(res) >= int(max_k) or (time.perf_counter() - t_start) >= float(min_window_s):
                break
        rec["cpu_core_s"] = sum(float(r.get("cpu_s") or 0.0) for r in res)
    n = max(1, len(res))
    out = {key: v for key, v in rec.items()}
    for key, v in rec.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and (key.endswith("_j") or key in ("wall_s", "cpu_core_s")):
            out[key] = v / n
    walls = [float(r["wall_s"]) for r in res]
    med = st.median(walls)
    out.update({"k_replays": len(res), "k_planned": k, "window_wall_s": rec["wall_s"], "op_wall_s": med,
                "op_wall_s_min": min(walls), "op_wall_s_max": max(walls),
                "op_wall_s_cv_pct": (100 * st.pstdev(walls) / (sum(walls) / len(walls))) if len(walls) > 1 and sum(walls) > 0 else None,
                "op_cpu_s": sum(float(r.get("cpu_s") or 0.0) for r in res) / n,
                "op_peak_rss_mb": max(float(r.get("peak_rss_mb") or 0.0) for r in res),
                "ok": all(r.get("returncode", 0) == 0 for r in res), "short_window": bool(rec["wall_s"] < float(min_window_s) * 0.9),
                "window_ge_min": bool(rec["wall_s"] >= float(min_window_s) * 0.9), "last": res[-1]})
    return out


def flat(prefix: str, rec: dict) -> dict:
    """Préfixe les champs d'énergie d'un enregistrement d'étape (enc_ / dec_ / inf_). Ne copie jamais d'objets internes."""
    skip = {"last", "op_wall_s_all"}
    return {f"{prefix}_{k}": v for k, v in rec.items() if k not in skip and not k.startswith("_")}
