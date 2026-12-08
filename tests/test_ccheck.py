"""Test SANS GPU ni CodeCarbon réel : (1) _Carbon en mode « puissance CPU imposée » avec un faux paquet codecarbon ; (2) phase `ccheck` de bout en bout (vrais encodeurs FFmpeg,
sonde NVML factice, faux CodeCarbon). Vérifie la plomberie et la comptabilité (CPU brut imposé, GPU net), PAS la science. Lancer : python3 tests/test_ccheck.py"""
import json, os, sys, tempfile, time, types
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import pandas as pd
from test_energy import make_probe
import ecovcm8_energy as EN

class FakeTracker:
    def __init__(self, **kw): self.kw = kw; self.t = {}
    def start(self): pass
    def start_task(self, name): self.t[name] = time.perf_counter()
    def stop_task(self, name):
        dt = time.perf_counter() - self.t.pop(name); f = self.kw.get("force_cpu_power")
        return types.SimpleNamespace(cpu_energy=(f if f else 5.0) * dt / 3.6e6, gpu_energy=30.0 * dt / 3.6e6, ram_energy=1.0 * dt / 3.6e6)
fake = types.ModuleType("codecarbon"); fake.OfflineEmissionsTracker = FakeTracker; fake.__version__ = "fake-0"; sys.modules["codecarbon"] = fake

def test_forced_accounting():
    EN._CC["obj"] = None; c = EN._Carbon(force_cpu_power=16.0)
    assert c.ok and c.info["force_cpu_power_w"] == 16.0 and c.tracker.kw["force_cpu_power"] == 16.0 and c.tracker.kw["tracking_mode"] == "machine"
    h = c.begin(); time.sleep(0.5); r = c.end(h, 0.5, {"cpu": 16.0, "gpu": 30.0, "ram": 1.0})
    assert abs(r["cc_cpu_net_j"] - 16.0 * 0.5) < 0.6, r                  # CPU BRUT = puissance imposée × durée (jamais « brut − repos » = 0)
    assert r["cc_gpu_net_j"] < 1.0, r                                    # GPU net du repos de même niveau ≈ 0
    assert "imposed" in r["cc_status"] and "ESTIMATE" in r["cc_status"]
    EN._CC["obj"] = None; c2 = EN._Carbon(); assert "force_cpu_power" not in c2.tracker.kw             # mode V7 inchangé
    h = c2.begin(); time.sleep(0.2); r2 = c2.end(h, 0.2, {"cpu": 5.0}); assert "cpu_load" in r2["cc_status"]
    EN._CC["obj"] = None
    print("OK test_forced_accounting")

def test_phase_ccheck():
    import test_e2e_synthetic as E, ecovcm8_lib as L, ecovcm8_config as C, ecovcm8_cli as CLI
    tmp = Path(tempfile.mkdtemp(prefix="ecovcm10_cc_")); data = tmp / "data"; proj = tmp / "proj"; E.make_dataset(data)
    os.environ["ECOVCM8_CONFIG"] = str(tmp / "cfg.json"); L.CONFIG_FILE = Path(os.environ["ECOVCM8_CONFIG"])
    ov = {"SEQUENCE_NAMES": E.SEQS, "FRAMES_PER_SEQ": E.N_FRAMES, "CODECS": C._codecs(h264=[30, 38, 46, 51], hevc=[30, 38, 46, 51], av1=[40, 50, 58, 63]),
          "ENERGY": {"min_window_s_codec": 0.6, "idle_seconds": 1, "recheck_seconds": 1, "recheck_every_s": 1e9}, "CALIBRATE": False}
    assert CLI.main(["init", "A_minimum", "--project", str(proj), "--dataset", str(data), "--override", json.dumps(ov)]) in (0, None)
    assert CLI.main(["prepare"]) == 0
    cfg = L.load_cfg(); P = L.paths(cfg)
    def _fake_probe(cfg_, P_, cc_w):
        p = make_probe(30.0, cpu_w=cfg_["ENERGY"]["cpu_w_per_core"], samples=P_.results / "raw_energy_samples_ccheck.jsonl"); EN._CC["obj"] = None
        p.cc = EN._Carbon(force_cpu_power=cc_w); return p
    CLI._cc_probe = _fake_probe
    assert CLI.main(["ccheck-cost"]) == 0 and (P.results / "cost_estimate_ccheck.json").exists()
    assert CLI.main(["ccheck", "--reps", "2", "--window-s", "4"]) == 0
    j = json.loads((P.results / "codecarbon_check.json").read_text(encoding="utf-8")); d = pd.read_csv(P.results / "codecarbon_check.csv")
    print(json.dumps(j["verdicts"]), "| lignes :", len(d)); print(d[["codec", "window_wall_s", "op_cpu_s", "ours_cpu_model_j", "cc_cpu_j", "ratio_cc_cpu_over_ours", "gpu_net_diff_w"]].round(3).to_string(index=False))
    assert len(d) == 6 and set(d.codec) == {"H264", "HEVC", "AV1_SVT"}
    assert j["verdicts"] == {"C1": True, "C2": True, "C3": True}, j["verdicts"]
    assert j["cc_cpu_power_imposed_w"] == 16.0 and "ESTIMÉ" in j["statut"] and "criteres_ecrits_avant_calcul" in j
    assert abs((d.cc_cpu_j / d.op_wall_s - 16.0)).max() < 2.0              # CPU CodeCarbon ≈ 16 W × durée de l'opération (opérations factices de ~0,1 s : gigue ±1 W observée ; ce n'est pas un critère C1–C4)
    print("OK test_phase_ccheck")

def test_unavailable_is_reported():
    """Sans paquet codecarbon : la phase écrit un verdict « INDISPONIBLE » et sort proprement (code 2), sans toucher aux autres résultats."""
    import ecovcm8_lib as L, ecovcm8_cli as CLI
    saved = sys.modules.pop("codecarbon"); sys.modules["codecarbon"] = None      # import -> ImportError
    try:
        CLI._cc_probe = lambda cfg_, P_, w: types.SimpleNamespace(cc=EN._Carbon(force_cpu_power=w))
        EN._CC["obj"] = None; rc = CLI.main(["ccheck"]); assert rc == 2, rc
        P = L.paths(L.load_cfg()); assert "INDISPONIBLE" in json.loads((P.results / "codecarbon_check.json").read_text(encoding="utf-8"))["verdict"]
    finally:
        sys.modules["codecarbon"] = saved; EN._CC["obj"] = None
    print("OK test_unavailable_is_reported")

if __name__ == "__main__":
    test_forced_accounting(); test_phase_ccheck(); test_unavailable_is_reported(); print("\nTOUT OK")
