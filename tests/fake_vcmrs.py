"""Faux VCM-RS (tests uniquement) : mêmes options de ligne de commande et même arborescence de sortie que la CLI officielle, mais le « codec » est un
quantificateur + zlib. Sert à exercer run_vcmrs / repeat_vcmrs (archivage .bin et journaux, énergie par composant, reprise) sans installer VCM-RS."""
from pathlib import Path

ENC = '''
import argparse, sys, zlib, os, json
from pathlib import Path
class _C:
    def process(self, ctx): ctx.data = bytes(b >> ctx.shift for b in ctx.data)
class Ctx: pass
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--output_dir"); ap.add_argument("--output_bitstream_fname"); ap.add_argument("--output_recon_fname"); ap.add_argument("--working_dir")
    ap.add_argument("--quality", type=int); ap.add_argument("--SourceWidth", type=int); ap.add_argument("--SourceHeight", type=int); ap.add_argument("--FrameRate"); ap.add_argument("--FramesToBeEncoded", type=int)
    ap.add_argument("--InputBitDepth"); ap.add_argument("--OutputBitDepth"); ap.add_argument("--InputChromaFormat"); ap.add_argument("--OutputChromaFormat"); ap.add_argument("src")
    a = ap.parse_args(); ctx = Ctx(); ctx.data = Path(a.src).read_bytes(); ctx.shift = max(1, min(7, a.quality // 8))
    for c_name in ["Quantize"]:
        component = _C()
        component.process(ctx)
    out = Path(a.output_dir) / a.output_bitstream_fname.format(bname="seq"); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(a.SourceWidth.to_bytes(4, "little") + a.SourceHeight.to_bytes(4, "little") + ctx.shift.to_bytes(1, "little") + zlib.compress(ctx.data, 6))
    print("fake vcmrs encoder ok", out)
main()
'''
DEC = '''
import argparse, zlib
from pathlib import Path
class _C:
    def process(self, ctx): ctx.data = bytes(min(255, b << ctx.shift) for b in ctx.data)
class Ctx: pass
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--InnerCodec"); ap.add_argument("--output_dir"); ap.add_argument("--output_recon_fname"); ap.add_argument("--output_video_format")
    ap.add_argument("--OutputBitDepth"); ap.add_argument("--OutputChromaFormat"); ap.add_argument("bitstream"); a = ap.parse_args()
    raw = Path(a.bitstream).read_bytes(); ctx = Ctx(); ctx.shift = raw[8]; ctx.data = zlib.decompress(raw[9:])
    for c_name in ["Dequantize"]:
        component = _C()
        component.process(ctx)
    out = Path(a.output_dir) / (a.output_recon_fname.format(bname="seq") + ".yuv"); out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(ctx.data)
    print("fake vcmrs decoder ok", out)
main()
'''

def make_fake_root(tmp: Path) -> Path:
    root = Path(tmp) / "fake_vcmrs_repo"; (root / "vcmrs").mkdir(parents=True)
    (root / "vcmrs" / "__init__.py").write_text("")
    (root / "vcmrs" / "encoder.py").write_text(ENC); (root / "vcmrs" / "decoder.py").write_text(DEC)
    return root
