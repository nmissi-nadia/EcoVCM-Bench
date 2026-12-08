"""Aides de test partagées : fabrique un split VisDrone-VID synthétique (densité croissante avec l'indice)."""
from pathlib import Path
import numpy as np, cv2

def make_split(root, split, n_seq, n_frames=10, short=(), extra=()):
    sd = Path(root) / split / "sequences"; ad = Path(root) / split / "annotations"; ad.mkdir(parents=True, exist_ok=True); sd.mkdir(parents=True, exist_ok=True)
    names = [f"seq{i:03d}_v" for i in range(n_seq)] + list(extra)
    for i, name in enumerate(names):
        (sd / name).mkdir(); nf = 3 if name in short else n_frames; lines = []
        for f in range(1, nf + 1):
            cv2.imwrite(str(sd / name / f"{f:07d}.jpg"), np.full((72, 128, 3), 100 + (i * 7) % 90, np.uint8))
            for t in range(1 + i):
                lines.append(f"{f},{t + 1},2,2,6,6,1,1,0,0")
        (ad / f"{name}.txt").write_text("\n".join(lines) + "\n")
