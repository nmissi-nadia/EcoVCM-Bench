"""Séquences de développement dans un AUTRE split (train / dev) : dev-candidates doit les lister ; la calibration doit pouvoir cibler ce split par son nom exact."""
import json, os, shutil, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "tests")); sys.path.insert(0, str(ROOT / "src"))
tmp = Path(tempfile.mkdtemp(prefix="ecovcm8_dev_")); os.environ["ECOVCM8_CONFIG"] = str(tmp / "proj" / "ecovcm8_config.json")   # AVANT d'importer la lib
import test_e2e_synthetic as T
data = tmp / "VisDrone"; T.make_dataset(data)
val = data / "VisDrone2019-VID-val"
for split in ("VisDrone2019-VID-train", "dev"):                       # un split « train » et un split nommé simplement « dev »
    (data / split / "sequences").mkdir(parents=True); (data / split / "annotations").mkdir(parents=True)
    name = "uavDEV_" + split.split("-")[-1] + "_v"
    shutil.copytree(val / "sequences" / T.SEQS[0], data / split / "sequences" / name); shutil.copy(val / "annotations" / f"{T.SEQS[0]}.txt", data / split / "annotations" / f"{name}.txt")
import ecovcm8_lib as L, ecovcm8_config as C
ok = True
def check(c, m):
    global ok; print(("  OK    " if c else "  ÉCHEC ") + m); ok &= bool(c)
check({s["split"] for s in L.list_sequences(data, "val")} == {"VisDrone2019-VID-val"}, "« val » ne sélectionne que le split d'analyse")
check({s["split"] for s in L.list_sequences(data, "dev")} == {"dev"}, "nom exact « dev » prioritaire (n'attrape pas d'autres dossiers)")
check({s["split"] for s in L.list_sequences(data, "VisDrone2019-VID-train")} == {"VisDrone2019-VID-train"}, "nom exact « train »")
cfg = C.build_config("calibration_dev", tmp / "proj", data, None, {"SEQUENCE_NAMES": ["uavDEV_train_v"], "SPLIT": "val", "FRAMES_PER_SEQ": 8})
cf = tmp / "proj" / "ecovcm8_config.json"; cf.parent.mkdir(parents=True); cf.write_text(json.dumps(cfg))
import ecovcm8_cli as CLI
check(CLI.main(["dev-candidates", "--n", "5"]) == 0, "dev-candidates (défaut : tous les splits sauf val)")
import pandas as pd
df = pd.read_csv(Path(cfg["PROJECT_DIR"]) / "results" / "dev_candidates.csv")
check(set(df.split) == {"VisDrone2019-VID-train", "dev"}, f"candidates trouvées dans train et dev, aucune dans val : {sorted(df.split.unique())}")
check(not (set(df.name) & set(C.SEQUENCES_V7)) and not any("val" in x for x in df.split), "aucune séquence d'analyse parmi les candidates")
print("\nTOUT OK" if ok else "\nÉCHEC"); sys.exit(0 if ok else 1)
