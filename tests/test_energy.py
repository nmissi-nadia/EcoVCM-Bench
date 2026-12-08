"""Tests de ecovcm8_energy SANS GPU : un faux NVML pilote la sonde (compteur d'énergie à puissance constante)."""
import sys, time, types, json, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ecovcm8_energy as EN

class FakeNVML:
    NVML_CLOCK_SM = 1
    def __init__(self, power_w=30.0, util=0.0, pstate=0): self.p, self.u, self.ps, self.t0 = power_w, util, pstate, time.perf_counter()
    def nvmlInit(self): pass
    def nvmlDeviceGetHandleByIndex(self, i): return object()
    def nvmlDeviceGetName(self, h): return b"FakeT4"
    def nvmlDeviceGetTotalEnergyConsumption(self, h): return int((time.perf_counter() - self.t0) * self.p * 1000)   # mJ
    def nvmlDeviceGetPowerUsage(self, h): return int(self.p * 1000)
    def nvmlDeviceGetPerformanceState(self, h): return self.ps
    def nvmlDeviceGetClockInfo(self, h, k): return 1590
    def nvmlDeviceGetUtilizationRates(self, h): return types.SimpleNamespace(gpu=self.u, memory=0)

def make_probe(power=30.0, cpu_w=8.0, samples=None):
    p = EN.EnergyProbe.__new__(EN.EnergyProbe)
    p.interval = 0.05; p.cpu_w = cpu_w; p.pynvml = FakeNVML(power); p.handle = object(); p.gpu_name = "FakeT4"
    p.has_gpu_counter = p.has_gpu_power = p.has_pstate = p.has_clock = True; p.gpu_error = None
    p.rapl = []; p.rapl_error = "absent"; p.samples_path = Path(samples) if samples else None; p._wn = 0; p.cc = None
    return p

def test_idle_and_net_energy():
    p = make_probe(30.0)
    idle = p.measure_idle(1.0, state="nocuda")
    assert abs(idle["gpu_idle_w"] - 30.0) < 1.5, idle
    # même puissance que le repos -> énergie GPU nette ~ 0 (c'est le critère de validation B1)
    with p.window(idle, "t") as rec:
        time.sleep(0.6); rec["cpu_core_s"] = 0.5
    assert rec["m_gpu_net_j"] < 1.0, rec["m_gpu_net_j"]
    assert abs(rec["m_cpu_model_j"] - 4.0) < 1e-9 and abs(rec["m_cpu_model_lo_j"] - 2.0) < 1e-9 and abs(rec["m_cpu_model_hi_j"] - 6.0) < 1e-9
    assert rec["m_status"] == "GPU_MEASURED_NET+CPU_MODELLED" and rec["idle_state"] == "nocuda"
    assert rec["gpu_pstate_start"] == 0 and rec["gpu_sm_clock_mean_mhz"] == 1590 and rec["gpu_util_max_pct"] == 0.0

def test_offset_is_visible():
    """Repos mesuré à 10 W puis GPU à 30 W sans charge : le net vaut ~20 W × durée (c'est le symptôme B1, désormais visible et étiqueté)."""
    p = make_probe(30.0); idle = {"idle_id": "x", "state": "nocuda", "gpu_idle_w": 10.0}
    with p.window(idle, "t") as rec:
        time.sleep(0.5); rec["cpu_core_s"] = 0.0
    assert 8.0 < rec["m_gpu_net_j"] < 12.0, rec["m_gpu_net_j"]
    assert rec["gpu_util_mean_pct"] == 0.0

def test_no_idle_never_silently_zero():
    p = make_probe(30.0)
    with p.window({}, "t") as rec:
        time.sleep(0.2)
    assert rec["m_gpu_net_j"] is None and "GPU_RAW_ONLY_NO_IDLE" in rec["m_status"] and rec["m_gpu_gross_j"] is not None

def test_replay_divides_by_k_and_archives_samples():
    tmp = Path(tempfile.mkdtemp()); sp = tmp / "s.jsonl"
    p = make_probe(30.0, samples=sp); idle = {"idle_id": "x", "state": "nocuda", "gpu_idle_w": 10.0}
    def op():
        time.sleep(0.05); return {"wall_s": 0.05, "cpu_s": 0.04, "returncode": 0, "peak_rss_mb": 5.0}
    r = EN.replay_measure(p, idle, op, t_est=0.05, min_window_s=1.0, max_k=100, label="enc")
    assert 18 <= r["k_replays"] <= 21 and r["window_ge_min"] and r["ok"]
    assert abs(r["op_cpu_s"] - 0.04) < 1e-9 and abs(r["cpu_core_s"] - 0.04) < 1e-9
    # énergie par opération ~ 20 W × 0,05 s (un peu plus à cause de la surcharge de la boucle de test)
    assert 0.6 < r["m_gpu_net_j"] < 1.6, r["m_gpu_net_j"]
    lines = sp.read_text().splitlines(); assert len(lines) == 1 and json.loads(lines[0])["samples"]
    assert "last" not in EN.flat("enc", r) and "enc_m_total_j" in EN.flat("enc", r)

def test_replay_stops_on_failure():
    p = make_probe(); calls = []
    def op():
        calls.append(1); return {"wall_s": 0.01, "cpu_s": 0.0, "returncode": 1 if len(calls) == 3 else 0}
    r = EN.replay_measure(p, {"idle_id": "x", "gpu_idle_w": 1.0}, op, 0.01, min_window_s=1.0)
    assert not r["ok"] and r["k_replays"] == 3

def test_idle_tracker_recheck():
    tmp = Path(tempfile.mkdtemp()); p = make_probe(); t = EN.IdleTracker(p, tmp / "idle.jsonl", seconds=0.2, recheck_seconds=0.1, recheck_every_s=0.3)
    a = t.get("nocuda"); assert t.maybe_recheck("nocuda") is a        # pas encore dû
    time.sleep(0.35); b = t.maybe_recheck("nocuda"); assert b is not a and b["recheck"]
    assert len((tmp / "idle.jsonl").read_text().splitlines()) == 2

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("OK", n)
