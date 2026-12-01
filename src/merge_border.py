"""Merge the re-rendered right-hand region into the full-frame passes (feathered)."""
import sys, os, shutil, json
# your path: data folder (final/, night/, border/, cache/).
# Set the LOFI_ROOT environment variable, or replace the default with your own folder.
import os as _os; ROOT = _os.environ.get('LOFI_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# your path: folder that contains these scripts (src/)
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import numpy as np, exr
# your path: under ROOT (your data folder)
B = f'{ROOT}/border'
X0, Y1, F = 1250, 900, 48
H, W = 1080, 1920
x = np.arange(W)[None, :]; y = np.arange(H)[:, None]
wx = np.clip((x - X0) / F, 0, 1)
wy = np.clip((Y1 - y) / F, 0, 1)
w = (wx * wy).astype(np.float32)[..., None]
for p in ['beauty', 'sun', 'candles', 'fairy', 'lamp', 'moon', 'nightsky']:
    # your path: under ROOT (your data folder)
    src = f'{ROOT}/final/{p}.exr' if p in ('beauty', 'sun', 'candles', 'fairy') else f'{ROOT}/night/{p}.exr'
    bak = src.replace('.exr', '_orig.exr')
    if not os.path.exists(bak):
        shutil.copy(src, bak)
    old = exr.read(bak)
    new = exr.read(f'{B}/{p}.exr')
    merged = old * (1 - w) + new * w
    exr.write(src, merged)
    d = np.abs(merged[..., :3] - old[..., :3]).mean(-1)
    ys, xs = np.nonzero(d > 0.02)
    print(f'{p}: changed pixels {len(ys)}', (xs.min(), xs.max(), ys.min(), ys.max()) if len(ys) else '')
    # seam check along the feather band: mean |new-old| just inside the region edge (should be tiny)
    band = (w[..., 0] > 0) & (w[..., 0] < 1)
    print(f'   feather-band mean |new-old| = {np.abs(new[..., :3] - old[..., :3])[band].mean():.5f}')
# your path: under ROOT (your data folder)
pj = f'{ROOT}/final/points.json'
if not os.path.exists(pj.replace('.json', '_orig.json')):
    shutil.copy(pj, pj.replace('.json', '_orig.json'))
shutil.copy(f'{B}/points.json', pj)
print('bulbs now', len(json.load(open(pj))['bulbs']))
