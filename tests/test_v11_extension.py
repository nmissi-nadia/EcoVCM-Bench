"""Test V11/T10X sur données synthétiques (vrais encodeurs FFmpeg, détecteur factice, aucun GPU) :
 - `encode --codecs` : n'encode que les codecs demandés ; codec inconnu refusé ; relance idempotente ;
 - exp_hash inchangé par l'ajout de points, de presets et de QP VCM-RS (les résultats déjà faits restent valables) ;
 - `analyze` : analyse PRINCIPALE = points confirmatoires seuls (results/), sensibilité post-hoc (results/sensibilite_post_hoc/), facteur preset (results/presets/) ;
 - figures F9 (presets) et F10 (sensibilité) ; la vue principale ne contient ni point post-hoc ni preset.
Lancer : python3 tests/test_v11_extension.py"""
import json, os, shutil, sys, tempfile
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tests"))
import test_e2e_synthetic as T
from test_energy import make_probe
import ecovcm8_lib as L, ecovcm8_config as C, ecovcm8_runs as R, ecovcm8_cli as CLI, ecovcm8_analysis as A
chk = T.check

def main():
    tmp = Path(tempfile.mkdtemp(prefix="ecovcm11_")); data = tmp / "data"; proj = tmp / "proj"; T.make_dataset(data)
    os.environ["ECOVCM8_CONFIG"] = str(tmp / "ecovcm8_config.json"); L.CONFIG_FILE = Path(os.environ["ECOVCM8_CONFIG"])
    prim = {"H264": [30, 38, 46, 51], "HEVC": [30, 38, 46, 51], "AV1_SVT": [40, 50, 58, 63]}
    union = {"H264": [24, 30, 38, 46, 51], "HEVC": [24, 30, 38, 46, 51], "AV1_SVT": [36, 40, 50, 58, 63]}
    pre = [e for e in C._codecs(prim["H264"], prim["HEVC"], prim["AV1_SVT"], h264_presets=("veryfast", "slow"), hevc_presets=("veryfast", "slow")) if e["name"] not in ("H264", "HEVC", "AV1_SVT")]
    codecs = C._codecs(union["H264"], union["HEVC"], union["AV1_SVT"]) + pre
    ov = {"SEQUENCE_NAMES": T.SEQS, "FRAMES_PER_SEQ": T.N_FRAMES, "CODECS": codecs, "PRIMARY": {"CODECS": prim, "VCMRS_QUALITIES": [30, 35, 40, 45]},
          "ENERGY": {"min_window_s_codec": 0.6, "min_window_s_detect": 0.4, "idle_seconds": 1, "recheck_seconds": 1, "recheck_every_s": 1e9},
          "REPS": {"main": 1, "extra_reps": 0, "extra_rep_sequences": []}, "CALIBRATE": False, "VCMRS": {"QUALITIES": [25, 30, 35, 40, 45]}}
    base = {k: v for k, v in ov.items() if k not in ("CODECS", "PRIMARY")}; ov0 = dict(base, CODECS=C._codecs(prim["H264"], prim["HEVC"], prim["AV1_SVT"])); ov0["VCMRS"] = {"QUALITIES": [30, 35, 40, 45]}
    c_old = C.build_config("A_minimum", proj, data, None, ov0); c_new = C.build_config("A_minimum", proj, data, None, ov)
    chk(L.exp_hash(c_old) == L.exp_hash(c_new), f"exp_hash identique avec points ajoutés, presets et QP 25 ({L.exp_hash(c_new)}) : les résultats T10 restent réutilisables")
    chk(CLI.main(["init", "A_minimum", "--project", str(proj), "--dataset", str(data), "--override", json.dumps(ov)]) == 0, "init")
    cfg = L.load_cfg(); P = L.paths(cfg); chk(CLI.main(["prepare"]) == 0, "prepare")
    CLI._probe = lambda cfg_, tag: make_probe(30.0, cpu_w=cfg_["ENERGY"]["cpu_w_per_core"], samples=P.results / f"raw_energy_samples_{tag}.jsonl")
    os.environ["ECOVCM8_ACCEPT_BLOCKS"] = "1"
    print("== encode --codecs")
    try: CLI.main(["encode", "--codecs", "H264,NOPE"]); chk(False, "codec inconnu refusé")
    except SystemExit as e: chk("inconnus" in str(e), "codec inconnu refusé avec message clair")
    sel = cfg["SEQUENCE_NAMES"]
    p_core = R.plan_baseline_tasks(cfg, sel, enabled_names={"H264", "HEVC", "AV1_SVT"}); p_pre = R.plan_baseline_tasks(cfg, sel, enabled_names={"H264-veryfast", "H264-slow", "HEVC-veryfast", "HEVC-slow"})
    chk(CLI.main(["encode", "--codecs", "H264,HEVC,AV1_SVT"]) == 0, "passe A : encodage des codecs de référence seuls")
    done = {r["key"] for r in L.read_jsonl(P.results / "stage_encode.jsonl")}
    chk(done == {t["key"] for t in p_core} and not done & {t["key"] for t in p_pre}, f"seulement les {len(p_core)} tâches des codecs de référence (aucun preset)")
    n0 = len(done); CLI.main(["encode", "--codecs", "H264,HEVC,AV1_SVT"]); chk(len(L.read_jsonl(P.results / "stage_encode.jsonl")) == n0, "relance idempotente (rien n'est refait)")
    chk(CLI.main(["encode", "--codecs", "H264-veryfast,H264-slow,HEVC-veryfast,HEVC-slow"]) == 0, "passe B : presets")
    done2 = {r["key"] for r in L.read_jsonl(P.results / "stage_encode.jsonl")}; chk(done2 == {t["key"] for t in p_core} | {t["key"] for t in p_pre}, "encodages = référence + presets, sans doublon")
    print("== decode / détection"); chk(CLI.main(["decode"]) == 0, "decode")
    L.get_detector = T.fake_detector; L.warmup_detector = lambda cfg_, det_, n=3: [0.0]
    chk(CLI.main(["reference"]) == 0 and CLI.main(["detect"]) == 0 and CLI.main(["quality"]) == 0, "références, détection, qualité")
    print("== analyze : vue principale / sensibilité / presets"); chk(CLI.main(["analyze"]) == 0, "analyze")
    R_ = P.results; prim_df = pd.read_csv(R_ / "benchmark_v8.csv"); all_df = pd.read_csv(R_ / "benchmark_all_codecs.csv")
    chk(set(prim_df.codec) == {"H264", "HEVC", "AV1_SVT"}, f"principale : codecs de référence seuls ({sorted(prim_df.codec.unique())})")
    chk(all(set(prim_df[prim_df.codec == c].value) == set(v) for c, v in prim.items()), "principale : EXACTEMENT les 4 valeurs confirmatoires par codec")
    chk(len(all_df) > len(prim_df) and any(n.startswith("H264-") for n in all_df.codec), "tables brutes (all_codecs) : tous les points et presets")
    ext = pd.read_csv(R_ / "sensibilite_post_hoc" / "benchmark_vue.csv"); chk(all(set(ext[ext.codec == c].value) == set(v) for c, v in union.items()) and set(ext.codec) == {"H264", "HEVC", "AV1_SVT"}, "sensibilité : toutes les valeurs, sans presets")
    pdf = pd.read_csv(R_ / "presets" / "benchmark_vue.csv"); chk({"H264", "H264-veryfast", "H264-slow", "HEVC", "HEVC-veryfast", "HEVC-slow"} <= set(pdf.codec) and "AV1_SVT" not in set(pdf.codec), "presets : x264 et x265, tous presets, sans AV1")
    for d in ("", "sensibilite_post_hoc", "presets"):
        chk((R_ / d / "pairwise_summary.csv").exists() and (R_ / d / "iso_precision_status.csv").exists() and (R_ / d / "decision_H.json").exists(), f"tables d'analyse écrites dans « {d or 'results'} »")
    print("== figures"); chk(CLI.main(["figures"]) == 0, "figures"); names = sorted(p.name for p in P.figures.glob("*.png"))
    chk(any(n.startswith("F9") for n in names) and any(n.startswith("F10") for n in names) and any(n.startswith("F1_") for n in names), f"F1…F8 + F9 (presets) + F10 (sensibilité) : {names}")
    f1 = pd.read_csv(next(P.figures.glob("F1_*.csv"))); chk(set(f1.codec) <= {"H264", "HEVC", "AV1_SVT"}, "F1 (principale) ne montre aucun preset")
    print("== consolidate (CLI) = vue principale"); chk(CLI.main(["consolidate"]) == 0 and set(pd.read_csv(R_ / "benchmark_v8.csv").codec) == {"H264", "HEVC", "AV1_SVT"}, "consolidate écrit la vue principale")
    import ecovcm8_figures as F
    st = F._style([f"c{i}" for i in range(12)]); chk(len(set(st.values())) == 12, "palette : 12 codecs → 12 couples (couleur, marqueur) distincts")
    print("== signature du détecteur")
    base = {"weights": "/content/ecovcm_run_v8_T10/models/yolov8n.pt", "backend": "pytorch", "device": "cuda:0", "imgsz": 640, "conf": 0.001,
            "nms_iou": 0.5, "class_mode": "coco", "ultralytics": "8.4.227", "openvino": None}
    s0 = L.detector_signature(base); chk(s0 == "d79235bb", f"signature = celle de T10 ({s0})")                       # signature réelle de T10
    chk(L.detector_signature(dict(base, weights="/content/ecovcm_run_v8_T10X/models/yolov8n.pt")) == s0, "indépendante du dossier du run")
    chk(L.detector_signature(dict(base, ultralytics="9.0.0")) != s0, "une autre version d'Ultralytics change la signature")                  # une autre version d'Ultralytics reste détectée

    (print("conservé :", tmp) if os.environ.get("KEEP") else shutil.rmtree(tmp, ignore_errors=True)); print(f"\n{'TOUT OK' if T.FAILS == 0 else str(T.FAILS) + ' ÉCHEC(S)'}"); return T.FAILS

if __name__ == "__main__":
    sys.exit(1 if main() else 0)
