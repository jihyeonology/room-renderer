"""Per-frame compositor: interior passes + animated outside + camera/film look.
All animation is periodic with period LOOP, so frame N == frame 0."""
import json
import math
import sys
import numpy as np
import cv2

# your path: data folder (final/, night/, border/, cache/).
# Set the LOFI_ROOT environment variable, or replace the default with your own folder.
import os as _os; ROOT = _os.environ.get('LOFI_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
# your path: folder that contains these scripts (src/)
sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import exr
import outside as OUT

LOOP = OUT.LOOP


def periodic_noise(seed, n_terms=6, fmin=0.3, fmax=6.0, loop=LOOP):
    """Sum of sinusoids whose frequencies are integer multiples of 1/LOOP -> exactly periodic."""
    r = np.random.default_rng(seed)
    m = np.round(np.exp(r.uniform(np.log(fmin * loop), np.log(fmax * loop), n_terms))).astype(int)
    m = np.maximum(m, 1)
    a = r.uniform(0.4, 1.0, n_terms) / np.sqrt(m / m.min())
    a /= a.sum()
    ph = r.uniform(0, 2 * np.pi, n_terms)
    def f(t):
        return float(np.sum(a * np.sin(2 * np.pi * m * t / loop + ph)))
    return f


def disc_kernel(d):
    r = d / 2.0
    n = int(math.ceil(r)) * 2 + 1
    yy, xx = np.mgrid[:n, :n] - n // 2
    k = np.clip(r + 0.5 - np.sqrt(xx ** 2 + yy ** 2), 0, 1).astype(np.float32)
    return k / k.sum()


def big_blur(img, sigma):
    """Gaussian blur with large sigma, done on a downsampled copy (fast)."""
    H, W = img.shape[:2]
    f = 1
    while sigma / f > 6 and f < 16:
        f *= 2
    if f == 1:
        return cv2.GaussianBlur(img, (0, 0), sigma)
    small = cv2.resize(img, (W // f, H // f), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / f)
    out = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    return out


def aces(x):
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1)


class Compositor:
    def __init__(self, D, k_out=0.40, exposure=1.45, sat=1.14, vig=0.40):
        self.D = D
        self.beauty = exr.read(f'{D}/beauty.exr')
        self.H, self.W = self.beauty.shape[:2]
        self.scale = self.W / 1920.0
        self.candles = exr.read(f'{D}/candles.exr')[..., :3]
        self.fairy = exr.read(f'{D}/fairy.exr')[..., :3]
        try:
            self.sunp = exr.read(f'{D}/sun.exr')[..., :3]
        except Exception:
            self.sunp = None
        self.mask = np.clip(exr.read(f'{D}/mask.exr')[..., 0], 0, 1)
        sky = exr.read(f'{D}/sky.exr')
        self.out = OUT.Outside(f'{D}/cam.json', sky, alpha=self.beauty[..., 3])
        self.pts = json.load(open(f'{D}/points.json'))
        self.cam = json.load(open(f'{D}/cam.json'))
        self.k_out = 0.13 * k_out
        self.exposure = exposure
        self.sat = sat
        s = self.scale
        H, W = self.H, self.W
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        self.yy, self.xx = yy, xx
        # --- candle flicker field (each flame flickers on its own)
        fl = [p for _, p in self.pts['flames'] if 0 <= p[0] < W and 0 <= p[1] < H]
        self.flames = fl
        self.flick_f = [periodic_noise(100 + i, 8, 0.4, 9.0) for i in range(len(fl))]
        sig = 140 * s
        ws = [np.exp(-((xx - p[0]) ** 2 + (yy - p[1]) ** 2) / (2 * sig ** 2)) for p in fl]
        self.flame_w = np.stack(ws, 0) if ws else None
        self.flame_wsum = (self.flame_w.sum(0) + 1e-6) if ws else None
        # --- fairy twinkle field
        bl = [p for p in self.pts['bulbs'] if 0 <= p[0] < W and 0 <= p[1] < H]
        self.bulbs = bl
        self.bulb_f = [periodic_noise(500 + i, 3, 0.05, 0.4) for i in range(len(bl))]
        self.bulb_sig = 16 * s
        s2 = 2 * self.bulb_sig ** 2
        R = int(3 * self.bulb_sig)
        self.bulb_patches = []
        Wb = np.zeros((H, W), np.float32)
        for p in bl:
            x0, x1 = int(max(0, p[0] - R)), int(min(W, p[0] + R))
            y0, y1 = int(max(0, p[1] - R)), int(min(H, p[1] + R))
            if x1 <= x0 or y1 <= y0:
                self.bulb_patches.append(None)
                continue
            w = np.exp(-((xx[y0:y1, x0:x1] - p[0]) ** 2 + (yy[y0:y1, x0:x1] - p[1]) ** 2) / s2).astype(np.float32)
            self.bulb_patches.append((y0, y1, x0, x1, w))
            Wb[y0:y1, x0:x1] += w
        self.bulb_norm = (np.clip(Wb, 0, 1) / (Wb + 1e-6)).astype(np.float32)
        # --- curtain sway: hanging from the top, more movement lower down
        ys = np.nonzero(self.mask > 0.5)[0]
        self.cur_top = ys.min() if len(ys) else 0
        self.cur_bot = ys.max() if len(ys) else H
        self.mask_soft = cv2.GaussianBlur(self.mask, (0, 0), 3 * s)
        # --- dust motes (Lissajous paths, integer cycles per loop)
        r = np.random.default_rng(9)
        wx0, wx1 = self.out.x0, self.out.x1
        wy0, wy1 = self.out.y0, self.out.y1
        self.dust = []
        for i in range(46):
            cx = r.uniform(wx0 - 160 * s, wx1 + 80 * s)
            cy = r.uniform(wy0 + 0.45 * (wy1 - wy0), H * 0.90)
            ax = r.uniform(20, 90) * s; ay = r.uniform(15, 70) * s
            mx = int(r.integers(1, 3)); my = int(r.integers(1, 3))
            near = r.random() < 0.18
            size = (r.uniform(2.5, 6.0) if near else r.uniform(0.7, 1.6)) * s
            br = r.uniform(0.3, 1.0) * (0.35 if near else 1.0)
            self.dust.append((cx, cy, ax, ay, mx, my, r.uniform(0, 6.28), r.uniform(0, 6.28), size, br,
                              periodic_noise(900 + i, 2, 0.05, 0.3)))
        # --- steam
        self.steam = self.pts['steam'][0] if self.pts['steam'] else None
        n = 256
        self.steam_tex = OUT.fbm_texture(n, 5, 4, 0.55, 61)
        self.steam_tex2 = OUT.fbm_texture(n, 5, 4, 0.55, 62)
        # --- static post bits
        cx, cy = W / 2, H / 2
        rr = np.sqrt(((xx - cx) / (W / 2)) ** 2 + ((yy - cy) / (H / 2)) ** 2 * 0.6)
        self.vignette = (1 - vig * np.clip(rr, 0, 1.4) ** 2.2)[..., None].astype(np.float32)
        self.bokeh = disc_kernel(max(2.0, 4.5 * s))
        self.sun_px = self.cam['sun_px']
        sky_m = np.zeros((H, W), np.float32)
        o = self.out
        sky_m[o.y0:o.y1, o.x0:o.x1] = (o.el > 0.004).astype(np.float32)
        self.sky_region = (sky_m * (1 - self.beauty[..., 3]))[..., None]

    # ------------------------------------------------------------------ interior
    def interior(self, t, sun_T):
        b = self.beauty.copy()
        rgb = b[..., :3]
        if self.flame_w is not None:
            f = np.array([1 + 0.10 * fn(t) for fn in self.flick_f], np.float32)
            F = np.tensordot(f, self.flame_w, axes=(0, 0)) / self.flame_wsum
            near = np.clip(self.flame_wsum, 0, 1)
            F = 1 + (F - 1) * near
            rgb += self.candles * (F[..., None] - 1)
        if self.bulbs:
            Fb = np.zeros((self.H, self.W), np.float32)
            for patch, fn in zip(self.bulb_patches, self.bulb_f):
                if patch is None:
                    continue
                y0, y1, x0, x1, w = patch
                Fb[y0:y1, x0:x1] += w * (0.16 * fn(t))
            Fb *= self.bulb_norm
            rgb += self.fairy * Fb[..., None]
        if self.sunp is not None:
            rgb += self.sunp * (sun_T - 1.0)
        b[..., :3] = np.maximum(rgb, 0)
        # curtain sway (warp only curtain pixels)
        s = self.scale
        hgt = np.clip((self.yy - self.cur_top) / max(1, self.cur_bot - self.cur_top), 0, 1)
        dx = (1.6 * math.sin(2 * math.pi * 3 * t / LOOP + 0.0) * np.sin(self.yy * 0.012 / s + 2 * math.pi * 5 * t / LOOP)
              + 0.9 * np.sin(2 * math.pi * 7 * t / LOOP + self.xx * 0.02 / s)) * s * hgt ** 1.3
        dy = 0.25 * dx
        mx = (self.xx + dx * self.mask_soft).astype(np.float32)
        my = (self.yy + dy * self.mask_soft).astype(np.float32)
        self._last_warp = (mx, my)
        b = cv2.remap(b, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return b

    # ------------------------------------------------------------------ overlays
    def add_dust(self, img, t, light):
        s = self.scale
        for (cx, cy, ax, ay, mx, my, px, py, size, br, fn) in self.dust:
            x = cx + ax * math.sin(2 * math.pi * mx * t / LOOP + px)
            y = cy + ay * math.sin(2 * math.pi * my * t / LOOP + py) + 6 * s * fn(t)
            R = int(size * 3 + 2)
            x0, x1 = int(max(0, x - R)), int(min(self.W, x + R + 1))
            y0, y1 = int(max(0, y - R)), int(min(self.H, y + R + 1))
            if x1 <= x0 or y1 <= y0:
                continue
            iy, ix = int(min(self.H - 1, max(0, y))), int(min(self.W - 1, max(0, x)))
            lv = light[iy, ix]
            bg = float(img[iy, ix].mean())
            tw = 0.55 + 0.45 * math.sin(2 * math.pi * (mx + my) * t / LOOP + px * 3)
            yy = self.yy[y0:y1, x0:x1]; xx = self.xx[y0:y1, x0:x1]
            g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * (size * 0.6) ** 2))
            add = lv * br * tw * 0.6
            lim = 0.35 * bg / (float(add.mean()) + 1e-6)
            img[y0:y1, x0:x1] += g[..., None] * add * min(1.0, lim)
        return img

    def add_steam(self, img, t, night=0.0, ex_comp=1.0):
        if self.steam is None:
            return img
        s = self.scale
        sx, sy = self.steam[0], self.steam[1]
        w, h = int(150 * s), int(300 * s)
        x0, y0 = int(sx - w / 2), int(sy - h)
        x0c, y0c = max(0, x0), max(0, y0)
        x1c, y1c = min(self.W, x0 + w), min(self.H, int(sy))
        if x1c <= x0c or y1c <= y0c:
            return img
        yy, xx = np.mgrid[y0c:y1c, x0c:x1c].astype(np.float32)
        up = (sy - yy) / h                       # 0 at cup .. 1 top
        lateral = (xx - sx) / (w / 2)
        rise = 0.9                                # textures per loop (rises upward)
        n = self.steam_tex.shape[0]
        def samp(tex, tt):
            mxs = ((xx - x0) / w * 0.6 * n + 0.08 * n * np.sin(up * 4 + 2 * math.pi * 2 * tt / LOOP)).astype(np.float32)
            mys = (((yy - y0) / h * 0.8 + rise * tt / LOOP) * n).astype(np.float32)
            return cv2.remap(tex, mxs, mys % n, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        wgt = math.pi / 2 * t / LOOP
        a, b = math.cos(wgt), math.sin(wgt)
        nz = (a * samp(self.steam_tex, t) + b * samp(self.steam_tex, t - LOOP)) / math.sqrt(1 + 2 * a * b * 0.1)
        width = 0.22 + 0.55 * up
        plume = np.exp(-(lateral + 0.25 * np.sin(up * 5 + 2 * math.pi * t / LOOP * 2)) ** 2 / (2 * width ** 2))
        dens = np.clip(nz * 0.6 + 0.3, 0, 1) * plume * np.clip(1 - up, 0, 1) ** 1.6 * np.clip(up * 8, 0, 1)
        dens = cv2.GaussianBlur(dens, (0, 0), 3 * s)
        col = np.array([1.0, 0.86, 0.72], np.float32) * 0.22 * (1 - min(1.0, night)) ** 1.5 * ex_comp
        img[y0c:y1c, x0c:x1c] = img[y0c:y1c, x0c:x1c] * (1 - 0.05 * dens[..., None]) + col * dens[..., None]
        return img

    # ------------------------------------------------------------------ frame
    def frame(self, t, seed=None):
        outside = self.out.frame(t) * self.k_out
        outside = cv2.filter2D(outside, -1, self.bokeh)
        inter = self.interior(t, self.out.sun_T)
        return self.post(inter, outside, t, seed, self.exposure, 0.0)

    def post(self, inter, outside, t, seed, exposure, night):
        s = self.scale
        a = inter[..., 3:4]
        img = inter[..., :3] + (1 - a) * outside
        # dust lit by window light (blurred window brightness)
        light = big_blur((1 - a) * outside, 60 * s)
        light = np.minimum(light * 3.0, 3.0)
        img = self.add_dust(img, t, light)
        img = self.add_steam(img, t, night, self.exposure / exposure)
        if night > 0:   # faint reflection of the lit room on the glass at night
            veil = float(inter[..., :3].mean()) * 0.06 * night
            img += (1 - a) * np.array([1.0, 0.8, 0.6], np.float32) * veil
        img *= exposure
        # god rays from the sun through the window
        sxp, syp = self.sun_px
        f = 2
        bright = np.clip(img.mean(-1) - 1.2, 0, 8)[..., None] * self.sky_region
        bsm = cv2.resize(bright[..., 0], (self.W // f, self.H // f), interpolation=cv2.INTER_AREA)
        acc = bsm.copy()
        rays = bsm.copy()
        for i in range(6):
            sc = 1.0 + 0.04 * (2 ** i)
            Mt = np.array([[sc, 0, (1 - sc) * sxp / f], [0, sc, (1 - sc) * syp / f]], np.float32)
            rays = cv2.warpAffine(rays, Mt, (self.W // f, self.H // f), flags=cv2.INTER_LINEAR)
            acc = acc + rays * (0.82 ** i)
            rays = acc / (i + 2)
        acc = cv2.resize(acc, (self.W, self.H), interpolation=cv2.INTER_LINEAR)[..., None]
        img += acc * np.array([1.0, 0.62, 0.32], np.float32) * 0.035 * (1.0 - night)
        # bloom (multi-scale) + veiling glare
        hl = np.clip(img - 1.0, 0, 50)
        bloom = np.zeros_like(img)
        for sig, wgt in ((2.5, 0.45), (8, 0.28), (24, 0.16), (70, 0.10)):
            bloom += big_blur(hl, sig * s) * wgt
        img += bloom * 0.35 * np.array([1.0, 0.82, 0.66], np.float32)
        glare = big_blur(img, 240 * s)
        img += glare * 0.035
        # halation (red-orange glow around bright edges, film-like)
        halo = cv2.GaussianBlur(np.clip(img - 0.9, 0, 10), (0, 0), 5 * s)
        img += halo * np.array([0.10, 0.03, 0.0], np.float32)
        # white balance + grade
        img *= np.array([0.97, 0.99, 1.04], np.float32)
        img *= self.vignette
        # chromatic aberration (radial, very small)
        ca = 0.0007
        def scale_ch(ch, k):
            Mt = np.array([[1 + k, 0, -k * self.W / 2], [0, 1 + k, -k * self.H / 2]], np.float32)
            return cv2.warpAffine(ch, Mt, (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img = np.stack([scale_ch(img[..., 0], ca), img[..., 1], scale_ch(img[..., 2], -ca)], -1)
        out = aces(img)
        # gentle film curve: lifted blacks, warm highlights, slight desaturation of shadows
        lum = (out @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
        out = lum + (out - lum) * self.sat
        out = out * 0.975 + 0.016
        out = np.clip(out, 0, 1) ** (1 / 2.2)
        # grain (per frame, loop-safe: seed = frame index)
        rng = np.random.default_rng(seed if seed is not None else int(t * 1000))
        g = rng.standard_normal((self.H, self.W)).astype(np.float32)
        g = cv2.GaussianBlur(g, (0, 0), 0.6 * s)
        lum2 = np.clip(lum[..., 0], 0, 1)
        out = out + (g * 0.016 * (0.6 + 0.8 * (1 - np.sqrt(lum2))))[..., None]
        return np.clip(out, 0, 1)


if __name__ == '__main__':
    D = sys.argv[1]
    t = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    C = Compositor(D)
    import time
    t0 = time.time()
    f = C.frame(t, seed=0)
    print('frame', round(time.time() - t0, 2), 's')
    cv2.imwrite(sys.argv[3] if len(sys.argv) > 3 else f'{D}/frame.png', (f[..., ::-1] * 255 + 0.5).astype(np.uint8))


# ====================================================================== night + transition
def ease(x):
    x = min(1.0, max(0.0, x))
    return 0.5 - 0.5 * math.cos(math.pi * x)


def sstep(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


T_TR = 2 * LOOP          # transition length (must be a multiple of LOOP)
E_SUN0, E_NIGHT = 3.2, -6.0


class TimeOfDay(Compositor):
    def __init__(self, D, N, **kw):
        super().__init__(D, **kw)
        self.N = N
        self.lamp = exr.read(f'{N}/lamp.exr')[..., :3]
        self.moonp = exr.read(f'{N}/moon.exr')[..., :3]
        self.nsky = exr.read(f'{N}/nightsky.exr')[..., :3]
        # unclipped residual: interior = lamp + candles + fairy + a*sun + w*world reproduces the beauty exactly
        # at sunset (a=w=1) and is free of residual noise at night (a=w=0)
        self.world = self.beauty[..., :3] - self.sunp - self.candles - self.fairy - self.lamp
        self.out.moon_json = f'{N}/moon.json'
        import json as _j
        self.elevs = _j.load(open(f'{N}/skykeys/elevs.json'))
        self.keys = {}
        for e in self.elevs:
            path = f'{D}/sky.exr' if abs(e - E_SUN0) < 1e-6 else f'{N}/skykeys/sky_{e:+.2f}.exr'
            self.keys[e] = self.out.crop(exr.read(path))
        o = self.out
        win = (self.beauty[o.y0:o.y1, o.x0:o.x1, 3] < 0.5)
        self.win_crop = win
        probe = np.full((o.H, o.W, 3), -1.0, np.float32)
        lnd = o.land(probe, 0.0)
        self.land_mask = lnd[..., 0] >= 0
        k0 = self.keys[E_SUN0]
        self.world_ref = k0[win].mean(0)
        self.sun_az = math.atan2(self.out.sun[0], self.out.sun[1])
        rr = np.random.default_rng(3)
        ang = rr.uniform(0, 2 * np.pi, 400); rad = np.sqrt(rr.uniform(0, 1, 400)) * math.radians(0.2725)
        self.disc_off = (np.cos(ang) * rad, np.sin(ang) * rad)

    def sun_vis(self, e):
        """Fraction of the solar disc above the far shore's skyline (geometric)."""
        o = self.out
        el = math.radians(e) + self.disc_off[1]
        az = self.sun_az + self.disc_off[0] / max(1e-3, math.cos(math.radians(e)))
        u, v = o.dir_px(az.astype(np.float32), el.astype(np.float32))
        iu = np.clip(np.round(u).astype(int), 0, o.W - 1); iv = np.clip(np.round(v).astype(int), 0, o.H - 1)
        hidden = self.land_mask[iv, iu] | (el < math.radians(0.05))
        return float(1.0 - hidden.mean())

    @staticmethod
    def airmass(e):
        return 1.0 / (math.sin(math.radians(max(e, -0.5))) + 0.50572 * (max(e, -0.5) + 6.07995) ** -1.6364)

    def sun_px_at(self, e):
        o = self.out
        def raw(ee):
            u, v = o.dir_px(np.array([self.sun_az], np.float32), np.array([math.radians(ee)], np.float32))
            return float(u[0]) + o.x0, float(v[0]) + o.y0
        if not hasattr(self, '_sun_px_off'):
            r0 = raw(E_SUN0)
            self._sun_px_off = (self.cam['sun_px'][0] - r0[0], self.cam['sun_px'][1] - r0[1])
        r = raw(e)
        return (r[0] + self._sun_px_off[0], r[1] + self._sun_px_off[1])

    def _sun_vis(self, sky):
        m = (sky.max(-1) > 2000.0) & (~self.land_mask)
        if not m.any():
            return np.zeros(3, np.float32)
        return sky[m].sum(0)

    def sky_at(self, e):
        es = self.elevs
        if e >= es[0]:
            return self.keys[es[0]]
        if e <= es[-1]:
            return self.keys[es[-1]]
        for a, b in zip(es, es[1:]):
            if a >= e >= b:
                f = (a - e) / (a - b)
                return self.keys[a] * (1 - f) + self.keys[b] * f

    def state(self, tau, mode):
        """Everything that depends on the time of day. tau in [0, T_TR]; mode 'transition' or 'night'."""
        p = 1.0 if mode == 'night' else (0.0 if mode == 'sunset' else tau / T_TR)
        e = E_SUN0 + (E_NIGHT - E_SUN0) * ease(p)
        sky = self.sky_at(e)
        night = sstep(-0.5, -5.5, e)
        st = dict(e=e, sky=sky, night=night,
                  lit=0.22 + 0.23 * sstep(0.30, 0.88, p),
                  grad=sstep(-2.0, -5.8, e), stars=sstep(-3.0, -5.9, e), moon=sstep(-1.5, -5.6, e),
                  birds=1.0 - sstep(0.15, 0.45, night))
        # natural light gets a partial "eye adaptation" boost as it darkens (HDR-photo look);
        # man-made lights (city, lamps) keep their absolute brightness
        g = 1.0 + 2.0 * sstep(1.0, -3.0, e)
        st['sky'] = sky * g
        dm = self.airmass(e) - self.airmass(E_SUN0)
        trans = np.exp(-np.array([0.10, 0.17, 0.32], np.float32) * max(0.0, dm))
        st['sun_rgb'] = (trans * self.sun_vis(e)).astype(np.float32)
        w = sky[self.win_crop].mean(0) / (self.world_ref + 1e-9) * g
        xf = sstep(-2.5, -6.0, e)
        st['world_rgb'] = (w * (1 - xf)).astype(np.float32)
        st['nsky'] = xf * g
        st['moonp'] = sstep(-1.5, -5.6, e)
        st['sun_px'] = self.sun_px_at(e)
        if mode in ('night', 'sunset'):
            st['cache_key'] = mode
        h = sstep(2.0, -5.5, e)
        st['exposure'] = self.exposure * (self.E_n / self.exposure) ** h
        return st

    def set_night_exposure(self, E_n):
        self.E_n = E_n

    def interior_tod(self, t, st, sun_T):
        b = self.interior(t, 1.0)       # flicker, twinkle, curtain sway (sun pass handled below)
        # interior() already applied the curtain warp to the beauty; apply light changes on a warped basis
        warp = self._last_warp
        def W(x):
            return cv2.remap(x, warp[0], warp[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        rgb = b[..., :3]
        rgb += W(self.sunp) * (st['sun_rgb'] * sun_T - 1.0)
        rgb += W(self.world) * (st['world_rgb'] - 1.0)
        rgb += W(self.nsky) * (st['nsky'] * 0.13 / 20.0 * 2.5)
        rgb += W(self.moonp) * (st['moonp'] * 0.035) * np.array([0.80, 0.87, 1.0], np.float32)
        b[..., :3] = np.maximum(rgb, 0)
        return b

    def frame_tod(self, tau, seed, mode):
        t = tau % LOOP
        st = self.state(tau, mode)
        outside = self.out.frame_state(t, st) * self.k_out
        outside = cv2.filter2D(outside, -1, self.bokeh)
        sun_T = self.out.sun_T if st['e'] > -0.6 else 1.0
        inter = self.interior_tod(t, st, sun_T)
        self.sun_px = st['sun_px']
        return self.post(inter, outside, t, seed, st['exposure'], st['night'])
