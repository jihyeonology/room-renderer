"""Remove the thin specular sun glints on the window-frame edges.

The downward-facing edges of the top frame and the transom catch the low sun through their bevelled /
smooth-shaded edge normals (a real frame could not: the sun is above the horizon). Together with the grazing
glint on top of the bottom frame and on the inner edge of the left frame they read as thin straight lines of
light that thin out as the sun sets. Glint pixels are replaced by a clean frame edge (alpha x the frame's own
sun/sky level) in both the sun pass and the sky residual of the beauty, so the relit transition stays consistent.
The night look is unaffected: at night the interior is lamp + candles + fairy, independent of these two passes.
"""
import os
import shutil
import sys

# your path: data folder (final/, night/, border/, cache/).
# Set the LOFI_ROOT environment variable, or replace the default with your own folder.
import os as _os; ROOT = _os.environ.get('LOFI_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# your path: folder that contains these scripts (src/)
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import cv2
import numpy as np

import exr

# your path: under ROOT (your data folder)
D, N = f'{ROOT}/final', f'{ROOT}/night'
for p in ('sun', 'beauty'):
    bak = f'{D}/{p}_preglint.exr'
    if not os.path.exists(bak):
        shutil.copy(f'{D}/{p}.exr', bak)

beauty = exr.read(f'{D}/beauty_preglint.exr')
sun = exr.read(f'{D}/sun_preglint.exr')
C = exr.read(f'{D}/candles.exr')[..., :3] + exr.read(f'{D}/fairy.exr')[..., :3] + exr.read(f'{N}/lamp.exr')[..., :3]
a = beauty[..., 3]
s = sun[..., :3].copy()
w = beauty[..., :3] - s - C          # sky ("world") residual, as TimeOfDay computes it
H, W = a.shape
lum = lambda x: x.mean(-1)


def sstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


s_new, w_new = s.copy(), w.copy()

# ---- horizontal frame edges: (name, x0, x1, y0, y1, strength)
BANDS = [('top frame', 640, 1440, 118, 160, 1.0),
         ('transom', 640, 1440, 238, 286, 1.0),
         ('bottom frame top', 960, 1300, 744, 753, 0.85)]
for name, x0, x1, y0, y1, k in BANDS:
    sl = (slice(y0, y1), slice(x0, x1))
    ss, ww, aa = s[sl], w[sl], a[sl]
    allow = np.ones(aa.shape, bool)
    if name == 'bottom frame top':           # skip columns where something stands in front (the candle)
        allow &= (a[742, x0:x1] < 0.5)[None, :]
    opaque = (aa > 0.98) & allow
    base_s = np.median(ss[opaque & (lum(ss) < np.percentile(lum(ss[opaque]), 60))], 0)
    base_w = np.median(ww[opaque & (lum(ss) < np.percentile(lum(ss[opaque]), 60))], 0)
    ex = lum(ss) - aa * lum(base_s)[None, None]
    K = sstep(0.012, 0.07, ex) * allow
    K = np.clip(cv2.GaussianBlur(K.astype(np.float32), (0, 0), 0.7) * 1.4, 0, 1) * allow
    # taper at the band ends so nothing switches on/off abruptly
    tx = np.clip(np.minimum(np.arange(x1 - x0), np.arange(x1 - x0)[::-1]) / 12.0, 0, 1)[None, :]
    K = (K * tx * k)[..., None]
    s_new[sl] = ss + K * (aa[..., None] * base_s - ss)
    w_new[sl] = ww + K * (aa[..., None] * base_w - ww)
    print(f'{name}: peak sun {lum(ss).max():.2f} -> {lum(s_new[sl]).max():.3f}, px touched {(K[..., 0] > 0.05).sum()}, '
          f'base sun {base_s.mean():.4f} sky {base_w.mean():.4f}')

# ---- left frame inner edge (vertical line next to the sheer curtain): soften to a faint rim
y0, y1, xa, xb = 420, 662, 601, 617
for y in range(y0, y1):
    for arr, new in ((s, s_new), (w, w_new)):
        L, R = arr[y, xa], arr[y, xb]
        xs = np.arange(xa + 1, xb)
        tgt = L[None] + (R - L)[None] * ((xs - xa) / (xb - xa))[:, None]
        cur = arr[y, xa + 1:xb]
        if arr is s:
            ex = lum(cur) - lum(tgt)
            ty = min(1.0, (y - y0) / 20.0, (y1 - 1 - y) / 20.0)
            Kl = (sstep(0.03, 0.35, ex) * 0.75 * ty)[:, None]
        new[y, xa + 1:xb] = cur + Kl * (tgt - cur)
print(f'left frame edge: peak sun {lum(s[y0:y1, xa:xb]).max():.2f} -> {lum(s_new[y0:y1, xa:xb]).max():.3f}')

sun_out = sun.copy()
sun_out[..., :3] = s_new
beauty_out = beauty.copy()
beauty_out[..., :3] = beauty[..., :3] + (s_new - s) + (w_new - w)
exr.write(f'{D}/sun.exr', sun_out)
exr.write(f'{D}/beauty.exr', beauty_out)
d = np.abs(beauty_out[..., :3] - beauty[..., :3]).max(-1)
ys, xs = np.nonzero(d > 1e-4)
print('changed pixels', len(ys), (int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())) if len(ys) else '')
