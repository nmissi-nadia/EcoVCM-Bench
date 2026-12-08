"""Test de la règle de sélection V10 (données synthétiques, aucun GPU) : déterminisme, exclusion des séquences de développement, 1 séquence par groupe de densité, erreurs claires."""
import sys, tempfile
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import ecovcm8_lib as L

def make_split(root, split, n_seq, n_frames=10, short=()):
    sd = Path(root) / split / "sequences"; ad = Path(root) / split / "annotations"; ad.mkdir(parents=True); sd.mkdir(parents=True)
    for i in range(n_seq):
        name = f"seq{i:03d}_v"; (sd / name).mkdir(); nf = 3 if name in short else n_frames; lines = []
        for f in range(1, nf + 1):
            cv2.imwrite(str(sd / name / f"{f:07d}.jpg"), np.full((36, 64, 3), 100, np.uint8))
            for t in range(1 + i):                                    # densité croissante avec i
                lines.append(f"{f},{t + 1},2,2,6,6,1,1,0,0")
        (ad / f"{name}.txt").write_text("\n".join(lines) + "\n")

tmp = Path(tempfile.mkdtemp()); make_split(tmp, "VisDrone2019-VID-train", 23, short=("seq005_v",)); make_split(tmp, "VisDrone2019-VID-val", 7)
sel, tab = L.select_density_bins(tmp, "VisDrone2019-VID-train", 10, exclude=("seq002_v", "seq020_v"), frames_per_seq=8)
sel2, _ = L.select_density_bins(tmp, "VisDrone2019-VID-train", 10, exclude=("seq002_v", "seq020_v"), frames_per_seq=8)
assert sel == sel2, "non déterministe"
assert len(sel) == 10 and len(set(sel)) == 10
assert not ({"seq002_v", "seq020_v", "seq005_v"} & set(sel)), "exclusion (dev ou trop courte) non respectée"
assert (tab[tab.selected].groupby("bin").size() == 1).all() and tab[tab.selected].bin.nunique() == 10, "une séquence par groupe attendue"
dens = tab.set_index("name").loc[sel, "boxes_per_frame"].tolist(); assert dens == sorted(dens), "ordre de densité croissant attendu"
assert all("val" not in s for s in sel) and set(tab.split) == {"VisDrone2019-VID-train"}, "le split val ne doit jamais être touché"
print("sélection :", sel); print("densités :", dens)
try:
    L.select_density_bins(tmp, "VisDrone2019-VID-train", 30, frames_per_seq=8); raise SystemExit("ÉCHEC : trop peu de séquences non signalé")
except RuntimeError as e:
    print("OK erreur claire :", str(e)[:80])
try:
    L.select_density_bins(tmp, "VisDrone2019-VID-absent", 3); raise SystemExit("ÉCHEC : split absent non signalé")
except RuntimeError as e:
    print("OK erreur claire :", str(e)[:80])
print("TOUT OK")
