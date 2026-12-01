"""Animated, seamlessly looping view through the window: sunset sky (Blender sky render),
perspective cloud deck, distant ridges, a city on the far shore and a river whose waves
reflect all of it (sun glitter included). Everything is in linear radiance, in the units
of the Blender sky render; frame(t) is periodic in t with period LOOP."""
import json
import math
import numpy as np
import cv2

LOOP = 60.0            # seconds
H0 = 55.0              # eye height above the river (room on a hillside)


def fbm_texture(n, octaves, base, persistence, seed, aniso=(1.0, 1.0)):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n), np.float32)
    amp, tot = 1.0, 0.0
    size = base
    for o in range(octaves):
        gx = max(2, int(size * aniso[0]))
        gy = max(2, int(size * aniso[1]))
        g = rng.standard_normal((gy + 3, gx + 3)).astype(np.float32)
        up = cv2.resize(g, (int(n * (gx + 3) / gx), int(n * (gy + 3) / gy)), interpolation=cv2.INTER_CUBIC)
        out += amp * up[:n, :n]
        tot += amp
        amp *= persistence
        size *= 2
    out /= tot
    out = (out - out.mean()) / (out.std() + 1e-6)
    return out


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def remap(img, mx, my, border=cv2.BORDER_REFLECT):
    return cv2.remap(img, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=border)


class Outside:
    def __init__(self, cam_json, sky, alpha=None, seed=1):
        cam = json.load(open(cam_json))
        self.Wf, self.Hf = cam['res']
        self.fx = cam['fx']
        self.M = np.array(cam['matrix_world'], np.float64)[:3, :3]
        self.sun_px_full = cam['sun_px']
        sd = np.array(cam['sun_dir'])
        self.sun = sd / np.linalg.norm(sd)
        self.scale = self.Wf / 1920.0
        # work only inside the window's bounding box (+ margin)
        if alpha is not None:
            ys, xs = np.nonzero(alpha < 0.995)
            m = int(40 * self.scale)
            self.x0, self.x1 = max(0, xs.min() - m), min(self.Wf, xs.max() + m)
            self.y0, self.y1 = max(0, ys.min() - m), min(self.Hf, ys.max() + m)
        else:
            self.x0, self.y0, self.x1, self.y1 = 0, 0, self.Wf, self.Hf
        self.W, self.H = self.x1 - self.x0, self.y1 - self.y0
        self.sky_full = np.minimum(sky[..., :3].astype(np.float32), 6.0e4)
        self.sky = self.sky_full[self.y0:self.y1, self.x0:self.x1].copy()
        self.sun_px = (self.sun_px_full[0] - self.x0, self.sun_px_full[1] - self.y0)
        u = (np.arange(self.x0, self.x1) + 0.5)
        v = (np.arange(self.y0, self.y1) + 0.5)
        U, V = np.meshgrid(u, v)
        dc = np.stack([(U - self.Wf / 2) / self.fx, -(V - self.Hf / 2) / self.fx, -np.ones_like(U)], -1)
        d = dc @ self.M.T
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        self.d = d.astype(np.float32)
        self.el = np.arcsin(np.clip(d[..., 2], -1, 1)).astype(np.float32)
        self.az = np.arctan2(d[..., 0], d[..., 1]).astype(np.float32)
        self.cos_sun = np.clip(d @ self.sun, -1, 1).astype(np.float32)
        self.ang_sun = np.arccos(self.cos_sun).astype(np.float32)
        self._build_static()

    # ------------------------------------------------------------------ projection
    def project(self, d):
        dc = d @ self.M
        z = -dc[..., 2]
        z = np.where(np.abs(z) < 1e-6, 1e-6, z)
        u = self.Wf / 2 + self.fx * dc[..., 0] / z - 0.5 - self.x0
        v = self.Hf / 2 - self.fx * dc[..., 1] / z - 0.5 - self.y0
        return u.astype(np.float32), v.astype(np.float32)

    def dir_px(self, az, el):
        d = np.stack([np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el) * np.ones_like(az)], -1)
        return self.project(d)

    def sky_dir(self, az, el):
        u, v = self.dir_px(az, el)
        return remap(self.sky, u, v, cv2.BORDER_REPLICATE)

    # ------------------------------------------------------------------ static layers
    def _build_static(self):
        H, W = self.H, self.W
        az, el = self.az, self.el
        self.haze, self.ref = self.haze_ref(self.sky)
        self.ref0 = self.ref                      # sunset reference: absolute brightness of man-made lights
        self.a_axis = np.linspace(-1.2, 1.2, 12000)
        a_axis = self.a_axis

        def ridge(seed, D, hmin, hmax, rough):
            r = np.random.default_rng(seed)
            prof = np.zeros_like(a_axis)
            amp = 1.0
            for k in range(8):
                n = int(5 * 2 ** k)
                pts = r.standard_normal(n + 1)
                prof += amp * np.interp(a_axis, np.linspace(a_axis[0], a_axis[-1], n + 1), pts)
                amp *= rough
            prof = (prof - prof.min()) / (prof.max() - prof.min())
            hgt = hmin + (hmax - hmin) * prof ** 1.4
            return np.arctan((hgt - H0) / D)
        self.ridges = []
        for seed, D, hmin, hmax, rough, own in ((11, 13000.0, 120.0, 360.0, 0.55, (0.050, 0.040, 0.062)),
                                                (12, 7000.0, 60.0, 170.0, 0.5, (0.030, 0.032, 0.036))):
            top = ridge(seed, D, hmin, hmax, rough)
            self.ridges.append((D, np.interp(az, a_axis, top).astype(np.float32), np.array(own, np.float32)))
        # ---- city rows on the far shore
        self.shore_D = 2700.0
        self.e_shore = math.atan(H0 / self.shore_D)
        sun_az = math.atan2(self.sun[0], self.sun[1])
        self.city = []
        towers = []
        for row, (D, hmin, hmax, dens, tower_p) in enumerate(((3500.0, 14, 60, 0.95, 0.10), (3050.0, 10, 48, 0.9, 0.09),
                                                              (2780.0, 5, 22, 0.75, 0.0))):
            r = np.random.default_rng(100 + row)
            a = -0.95
            tops = np.full_like(a_axis, -1.0)
            ids = np.full(a_axis.shape, -1, np.int64)
            bid = 0
            while a < 0.95:
                w_m = r.uniform(12, 46)
                wa = w_m / D
                cw = math.exp(-((a - (sun_az - 0.10)) / 0.30) ** 2)
                if r.random() < dens * (0.45 + 0.55 * cw):
                    h = r.uniform(hmin, hmax) * (0.55 + 1.0 * cw)
                    if r.random() < tower_p * (0.25 + 1.6 * cw):
                        h = r.uniform(85, 210) * (0.55 + 0.45 * cw)
                        towers.append((a + wa / 2, math.atan((h - H0 + 4) / D), D))
                    m = (a_axis >= a) & (a_axis < a + wa)
                    tops[m] = np.arctan((h - H0 + 4) / D)
                    if r.random() < 0.3:
                        m2 = (a_axis >= a + wa * 0.3) & (a_axis < a + wa * 0.7)
                        tops[m2] = np.arctan((h * 1.12 - H0 + 4) / D)
                    ids[m] = bid
                    bid += 1
                a += wa * r.uniform(0.98, 1.3)
            top_px = np.interp(az, a_axis, tops).astype(np.float32)
            id_px = ids[np.clip(np.searchsorted(a_axis, az), 0, len(a_axis) - 1)]
            self.city.append((D, top_px, id_px, row))
        towers.sort(key=lambda x: -x[1])
        self.towers = towers[:4]
        self.water_mask = el < -self.e_shore
        r = np.random.default_rng(77)
        self.lamps = []
        a = -0.95
        while a < 0.95:
            a += r.uniform(14, 70) / self.shore_D
            if r.random() < 0.25:
                a += r.uniform(60, 200) / self.shore_D
            self.lamps.append((a, -self.e_shore + r.uniform(2.0, 6.0) / self.shore_D, r.uniform(0.25, 0.8)))
        # cloud textures (plane coordinates, metres)
        n = 2048
        self.ctex_n = n
        self.c_extent = (-14000.0, 14000.0, 0.0, 28000.0)
        w1 = fbm_texture(n, 4, 3, 0.5, 21)
        w2 = fbm_texture(n, 4, 3, 0.5, 22)
        base = fbm_texture(n, 6, 4, 0.52, 23)
        gx, gy = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
        tex = remap(base, gx + w1 * 30, gy + w2 * 30)
        self.cloud_tex = ((tex - tex.mean()) / tex.std()).astype(np.float32)
        self.cloud_hf = fbm_texture(n, 5, 24, 0.55, 24).astype(np.float32)
        # cloudlets (altocumulus): union of soft discs of several sizes, edges eroded by noise
        rr = np.random.default_rng(25)
        puffs = np.zeros((n, n), np.float32)
        for count, rad in ((1400, 26.0), (3800, 14.0), (9000, 7.0)):
            pts = np.ones((n, n), np.uint8)
            px = rr.integers(0, n, count); py = rr.integers(0, n, count)
            pts[py, px] = 0
            dist = cv2.distanceTransform(pts, cv2.DIST_L2, 5)
            puffs = np.maximum(puffs, np.clip(1 - dist / rad, 0, 1) ** 0.8)
        puffs = remap(puffs, gx + w1 * 12, gy + w2 * 12)
        puffs = puffs + 0.22 * self.cloud_hf
        self.puff_tex = ((puffs - puffs.mean()) / puffs.std()).astype(np.float32)
        self.cirrus_tex = fbm_texture(n, 6, 3, 0.6, 31, aniso=(0.25, 2.5))
        # water spectrum (fixed)
        r = np.random.default_rng(5)
        nw = 84
        lam = np.exp(r.uniform(np.log(0.12), np.log(22.0), nw))
        across = r.random(nw) < 0.6
        ang = np.where(across, np.pi / 2 + r.normal(0, 0.7, nw), r.uniform(0, 2 * np.pi, nw))
        k = 2 * np.pi / lam
        steep = r.uniform(0.025, 0.07, nw)
        w0 = 2 * np.pi / LOOP
        omega = np.maximum(1, np.round(np.sqrt(9.81 * k) / w0)) * w0
        self.waves = dict(lam=lam, ang=ang, k=k, amp=steep / k, omega=omega, ph=r.uniform(0, 2 * np.pi, nw))
        self.slick_tex = fbm_texture(512, 5, 3, 0.55, 41)          # wind patches on the river
        self.birds_spec = [(r.uniform(-0.06, 0.06), r.uniform(-0.012, 0.012), r.uniform(0, 6.28), r.uniform(3.2, 4.0))
                           for _ in range(5)]

    # ------------------------------------------------------------------ clouds
    def _plane_maps(self, alt, drift_x, scale=1.0):
        d = self.d
        dz = np.maximum(d[..., 2], 2e-3)
        t = (alt - H0) / dz
        X = (t * d[..., 0] - drift_x) * scale
        Y = (t * d[..., 1]) * scale
        X0, X1, Y0, Y1 = self.c_extent
        n = self.ctex_n
        return (X - X0) / (X1 - X0) * n, (Y - Y0) / (Y1 - Y0) * n, t

    def _loop_noise(self, tex, alt, v, t, scale=1.0, rho=0.15):
        w = np.pi / 2 * (t / LOOP)
        a, b = math.cos(w), math.sin(w)
        mx1, my1, dist = self._plane_maps(alt, v * t, scale)
        mx2, my2, _ = self._plane_maps(alt, v * (t - LOOP), scale)
        n1 = remap(tex, mx1, my1)
        n2 = remap(tex, mx2, my2)
        return (a * n1 + b * n2) / math.sqrt(1 + 2 * a * b * rho), dist

    def clouds(self, t, sky, haze=None, ref=None, night=0.0):
        H, W = self.H, self.W
        haze = self.haze if haze is None else haze
        sel = (self.el > 0.0015)
        v = 26.0
        nf, dist = self._loop_noise(self.cloud_tex, 2600.0, v, t)
        hf, _ = self._loop_noise(self.cloud_hf, 2600.0, v, t, rho=0.0)
        near_sun = smoothstep(0.95, 0.9995, self.cos_sun)
        c0 = 0.45 + 0.9 * near_sun + 0.25 * smoothstep(0.30, 0.0, self.el)
        dens = smoothstep(c0, c0 + 1.25, nf + 0.38 * hf) * sel
        dens = dens * smoothstep(0.0015, 0.03, self.el) * 0.92
        ks = max(1.0, 1.2 * self.scale)
        dens = cv2.GaussianBlur(dens, (0, 0), ks)
        shadow = np.zeros_like(dens)
        for off, wgt in ((3, 0.5), (8, 0.35), (18, 0.25), (34, 0.15)):
            o = max(1, int(off * self.scale))
            sh = np.zeros_like(dens)
            sh[:-o] = dens[o:]
            shadow += sh * wgt
        lit = np.exp(-2.4 * shadow)
        ang = self.ang_sun
        gold = np.array([1.00, 0.56, 0.24], np.float32)
        pink = np.array([1.00, 0.42, 0.36], np.float32)
        lav = np.array([0.74, 0.44, 0.56], np.float32)
        f1 = smoothstep(0.10, 0.45, ang)[..., None]
        f2 = smoothstep(0.45, 1.0, ang)[..., None]
        lit_col = gold * (1 - f1) + pink * f1
        lit_col = lit_col * (1 - f2) + lav * f2
        dark = np.array([0.30, 0.25, 0.36], np.float32)
        if night > 0:
            lit_col = lit_col * (1 - night) + np.array([0.55, 0.58, 0.74], np.float32) * night
            dark = dark * (1 - night) + np.array([0.17, 0.18, 0.26], np.float32) * night
        ref = self.ref if ref is None else ref
        g = 0.7
        cs = self.cos_sun
        hg = (1 - g * g) / (1 + g * g - 2 * g * cs) ** 1.5
        hg = hg / hg.max()
        # cloud radiance relative to the sky right behind it: lit undersides glow, bodies sit a bit darker
        skyl = sky.mean(-1, keepdims=True)
        base_l = np.maximum(skyl, ref * 0.25)
        rad = base_l * (dark * 1.1 + lit_col * (0.25 + 1.35 * lit)[..., None])
        thin = np.clip(dens * (1 - dens) * 4.0, 0, 1)
        rad = rad + ref * gold * (thin * hg * 1.5 * (1 - night))[..., None]
        if night > 0:   # city glow lights cloud bases near the horizon
            rad = rad + self.ref0 * np.array([0.020, 0.013, 0.009], np.float32) * night \
                * smoothstep(0.30, 0.02, self.el)[..., None]
        T = np.exp(-dens * 2.2)[..., None]
        out = sky * T + rad * (1 - T)
        hz = np.exp(-dist / 26000.0)[..., None]
        out = np.where(sel[..., None], out * hz + (sky * 0.7 + haze * 0.3) * (1 - hz), sky)
        cf, _ = self._loop_noise(self.cirrus_tex, 7500.0, 0.6 * v, t, rho=0.1)
        cd = smoothstep(0.9, 2.4, cf) * 0.5 * smoothstep(0.02, 0.22, self.el)
        crad = ref * (np.array([1.0, 0.62, 0.55], np.float32) * (1 - night) + np.array([0.6, 0.62, 0.75], np.float32) * night) \
            * (0.7 + 2.5 * hg * (1 - night))[..., None]
        out = out * (1 - 0.3 * cd[..., None]) + crad * cd[..., None] * 0.55
        sy, sx = int(self.sun_px[1]), int(self.sun_px[0])
        self.sun_T = float(np.exp(-3.0 * dens[sy, sx])) if (0 <= sy < H and 0 <= sx < W) else 1.0
        return out

    # ------------------------------------------------------------------ land + city
    def land(self, img, t, haze=None, ref=None, lit_level=0.22, night=0.0):
        el, az = self.el, self.az
        hz = self.haze if haze is None else haze
        ref = self.ref if ref is None else ref
        for D, top, own in self.ridges:
            m = (el < top)
            Tr = math.exp(-D / 6000.0)
            col = own * ref * 2.2
            lit = col * Tr + hz * (1 - Tr) * 0.88
            img = np.where(m[..., None], lit, img)
        for D, top, ids, row in self.city:
            m = (el < top) & (ids >= 0)
            Tr = math.exp(-D / 4800.0)
            base = np.array([0.030, 0.030, 0.042], np.float32) * ref * 2.0
            fl = 3.2 / D
            colw = 2.2 / D
            gi = np.floor(el / fl).astype(np.int64)
            gj = np.floor(az / colw).astype(np.int64)
            hsh = (gi * 73856093) ^ (gj * 19349663) ^ (ids * 83492791) ^ (row * 265443576)
            hsh = ((hsh * 2654435761) >> 7 & 0xFFFF) / 65535.0
            fu = (el / fl) - gi
            fv = (az / colw) - gj
            in_win = (fu > 0.25) & (fu < 0.75) & (fv > 0.15) & (fv < 0.70)
            lit = (hsh < lit_level) & in_win
            warm = np.where(((hsh * 7.0) % 1.0)[..., None] < 0.75, np.array([1.0, 0.66, 0.34], np.float32),
                            np.array([1.0, 0.86, 0.66], np.float32))
            facade = base + lit[..., None] * warm * self.ref0 * 0.9 * (0.5 + ((hsh * 13.0) % 1.0))[..., None]
            col = facade * Tr + hz * (1 - Tr) * 0.82
            img = np.where(m[..., None], col, img)
        return img

    def point_lights(self, img, t):
        """Shore lamps + red aviation beacons, drawn as small gaussians (become bokeh later)."""
        ref = self.ref0
        H, W = self.H, self.W
        layer = np.zeros_like(img)
        sig = 0.8 * self.scale
        pts = []
        for (a, e, k) in self.lamps:
            pts.append((a, e, (np.array([1.0, 0.70, 0.38], np.float32) if k > 0.4 else np.array([1.0, 0.9, 0.75], np.float32)) * ref * 4.0 * k))
        for i, (a, e, D) in enumerate(self.towers[:3]):
            ph = (t * 1.0 + i * 0.37) % 1.0
            blink = math.exp(-((ph - 0.15) / 0.08) ** 2)
            pts.append((a, e + 1.5 / D, np.array([1.0, 0.08, 0.05], np.float32) * ref * 14.0 * blink))
        A = np.array([p[0] for p in pts], np.float32)
        E = np.array([p[1] for p in pts], np.float32)
        u, v = self.dir_px(A, E)
        R = max(3, int(4 * self.scale))
        for (uu, vv, (_, _, c)) in zip(u, v, pts):
            if -5 < uu < W + 5 and -5 < vv < H + 5:
                x0, x1 = int(max(0, uu - R)), int(min(W, uu + R + 1))
                y0, y1 = int(max(0, vv - R)), int(min(H, vv + R + 1))
                if x1 <= x0 or y1 <= y0:
                    continue
                yy, xx = np.mgrid[y0:y1, x0:x1]
                g = np.exp(-((xx - uu) ** 2 + (yy - vv) ** 2) / (2 * sig * sig))
                layer[y0:y1, x0:x1] += g[..., None] * c
        return img + layer

    # ------------------------------------------------------------------ water
    def water(self, env_levels, t):
        m = self.water_mask
        d = self.d
        ys, xs = np.nonzero(m)
        dd = d[ys, xs]
        tpar = H0 / np.maximum(-dd[:, 2], 1e-5)
        X = tpar * dd[:, 0]
        Y = tpar * dd[:, 1]
        fp_x = tpar / self.fx
        fp_y = fp_x / np.maximum(-dd[:, 2], 1e-4)
        fp = np.sqrt(fp_x * fp_y)
        w = self.waves
        sx = np.zeros_like(X); sy = np.zeros_like(X); resid = np.zeros_like(X)
        for i in range(len(w['lam'])):
            ca, sa = math.cos(w['ang'][i]), math.sin(w['ang'][i])
            kk = w['k'][i]
            att = np.exp(-(2.2 * fp / w['lam'][i]) ** 2)
            c = np.cos(kk * (ca * X + sa * Y) - w['omega'][i] * t + w['ph'][i])
            s_amp = w['amp'][i] * kk
            sx += -s_amp * c * ca * att
            sy += -s_amp * c * sa * att
            resid += (s_amp ** 2) * 0.5 * (1 - att ** 2)
        # patchy wind: calm slicks and rougher bands (static in world space)
        sm = cv2.remap(self.slick_tex, ((X / 2600.0 + 1) * 256).astype(np.float32).reshape(1, -1),
                       ((Y / 2600.0) * 512).astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT).ravel() if len(X) < 32000 else None
        if sm is None:
            N0 = len(X); pad0 = (-N0) % 1024
            mxs = np.pad(((X / 2600.0 + 1) * 256).astype(np.float32), (0, pad0)).reshape(-1, 1024)
            mys = np.pad(((Y / 2600.0) * 512).astype(np.float32), (0, pad0)).reshape(-1, 1024)
            sm = cv2.remap(self.slick_tex, mxs, mys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).ravel()[:N0]
        patch = 0.45 + 0.75 * smoothstep(-0.8, 0.9, sm)
        sx *= patch; sy *= patch; resid *= patch ** 2
        nrm = np.stack([-sx, -sy, np.ones_like(sx)], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        vdotn = np.sum(dd * nrm, -1)
        rdir = dd - 2 * vdotn[:, None] * nrm
        rdir[:, 2] = np.abs(rdir[:, 2]) + 0.001
        rdir /= np.linalg.norm(rdir, axis=-1, keepdims=True)
        cos_i = np.clip(-vdotn, 0, 1)
        F = 0.02 + 0.98 * (1 - cos_i) ** 5
        u, v = self.project(rdir)
        rough = np.sqrt(resid) * self.fx * 2.0
        L = len(env_levels)
        lv = np.clip(np.log2(1 + rough / 1.2), 0, L - 1.001)
        i0 = np.floor(lv).astype(np.int32)
        fr = (lv - i0)[:, None]
        N = len(u)
        pad = (-N) % 1024
        U = np.pad(u, (0, pad)).reshape(-1, 1024)
        V = np.pad(v, (0, pad)).reshape(-1, 1024)
        samp = np.stack([cv2.remap(Lv, U, V, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[:N]
                         for Lv in env_levels], 0)
        idx = np.arange(N)
        refl = samp[i0, idx] * (1 - fr) + samp[np.minimum(i0 + 1, L - 1), idx] * fr
        hz = self.haze[ys, xs]
        body = hz * np.array([0.020, 0.028, 0.034], np.float32)
        col = F[:, None] * refl * 0.92 + (1 - F[:, None]) * body
        Tr = np.exp(-tpar / 9000.0)[:, None]
        col = col * Tr + hz * (1 - Tr) * 0.75
        return ys, xs, col

    # ------------------------------------------------------------------ birds
    def birds(self, img, t, alpha=1.0):
        t0, t1 = 16.0, 36.0
        if not (t0 - 1 < t < t1 + 1) or alpha <= 0.01:
            return img
        f = (t - t0) / (t1 - t0)
        dist = 135.0
        az_c = -0.65 + 1.45 * f
        el_c = 0.12 + 0.03 * math.sin(f * 3.0)
        ss = 4
        for (daz, del_, ph, fq) in self.birds_spec:
            az_b = az_c + daz
            el_b = el_c + del_ + 0.004 * math.sin(t * 0.9 + ph)
            u, v = self.dir_px(np.array([az_b], np.float32), np.array([el_b], np.float32))
            u, v = float(u[0]), float(v[0])
            if not (-20 < u < self.W + 20 and -20 < v < self.H + 20):
                continue
            span = 1.25 / dist * self.fx
            flap = math.sin(2 * math.pi * fq * t + ph)
            glide = 0.5 + 0.5 * math.sin(t * 0.7 + ph)
            wing = (0.35 * flap * (1 - 0.7 * glide)) * span
            R = int(span + 6)
            cx, cy = int(u), int(v)
            x0, y0 = cx - R, cy - R
            can = np.zeros(((2 * R) * ss, (2 * R) * ss), np.uint8)

            def P(px, py):
                return (int(((u - x0) + px) * ss), int(((v - y0) + py) * ss))
            half = span / 2
            pts = np.array([P(-half, wing), P(-half * 0.45, -wing * 0.2 - 0.12 * span), P(0, 0),
                            P(half * 0.45, -wing * 0.2 - 0.12 * span), P(half, wing)], np.int32)
            cv2.polylines(can, [pts], False, 255, thickness=max(2, int(0.13 * span * ss)), lineType=cv2.LINE_AA)
            cv2.ellipse(can, P(0, 0.03 * span), (max(2, int(0.16 * span * ss)), max(2, int(0.08 * span * ss))),
                        0, 0, 360, 255, -1, lineType=cv2.LINE_AA)
            a = cv2.resize(can.astype(np.float32) / 255.0, (2 * R, 2 * R), interpolation=cv2.INTER_AREA)
            ya, yb = max(0, y0), min(self.H, y0 + 2 * R)
            xa, xb = max(0, x0), min(self.W, x0 + 2 * R)
            if ya >= yb or xa >= xb:
                continue
            a = np.clip(a[ya - y0:yb - y0, xa - x0:xb - x0][..., None] * 1.1, 0, 0.92) * alpha
            reg = img[ya:yb, xa:xb]
            col = reg.mean(axis=(0, 1)) * 0.18
            img[ya:yb, xa:xb] = reg * (1 - a) + col * a
        return img

    # ------------------------------------------------------------------ time-of-day
    def crop(self, full):
        return np.minimum(full[..., :3].astype(np.float32), 6.0e4)[self.y0:self.y1, self.x0:self.x1]

    def haze_ref(self, sky):
        H, W = self.H, self.W
        u, v = self.dir_px(self.az[H // 2:H // 2 + 1, :], np.full((1, W), 0.004, np.float32))
        row = remap(sky, u, v, cv2.BORDER_REPLICATE)
        # haze varies slowly with azimuth: a sun touching the horizon must not leave a bright column
        from scipy.ndimage import median_filter
        med = median_filter(row[0].astype(np.float32), size=(151, 1), mode='nearest')[None]
        row = np.minimum(row, med * 1.6).astype(np.float32)
        sig = 30.0 * self.scale
        row = cv2.GaussianBlur(row, (0, 0), sigmaX=sig, sigmaY=0.1, borderType=cv2.BORDER_REPLICATE)
        haze = np.repeat(row, H, 0)
        return haze, float(np.percentile(haze[..., 1], 50))

    def night_layers(self):
        """Static night sky pieces (crop space, sky units): gradient+city glow, stars, moon."""
        if hasattr(self, '_night'):
            return self._night
        el = np.maximum(self.el, -0.01)
        r0 = self.ref0
        top = np.array([0.0030, 0.0062, 0.0180], np.float32) * r0
        hz = np.array([0.0110, 0.0115, 0.0210], np.float32) * r0
        f = np.exp(-el / 0.10)[..., None]
        grad = top * (1 - f) + hz * f
        grad = grad + np.array([0.020, 0.011, 0.007], np.float32) * r0 * np.exp(-el / 0.035)[..., None]
        # stars (fixed directions, faint because of city light)
        rng = np.random.default_rng(2024)
        n = 900
        az = rng.uniform(-0.9, 0.9, n); elv = np.arcsin(rng.uniform(np.sin(0.05), np.sin(0.75), n))
        mag = rng.pareto(2.2, n) + 1.0
        u, v = self.dir_px(az.astype(np.float32), elv.astype(np.float32))
        stars = np.zeros((self.H, self.W), np.float32)
        keep = (u > 1) & (u < self.W - 2) & (v > 1) & (v < self.H - 2)
        self.star_list = [(float(uu), float(vv), float(min(mm, 6.0)), k) for k, (uu, vv, mm) in
                          enumerate(zip(u[keep], v[keep], mag[keep]))]
        # moon
        mj = json.load(open(self.moon_json)) if getattr(self, 'moon_json', None) else None
        moon = np.zeros((self.H, self.W, 3), np.float32)
        if mj:
            md = np.array(mj['moon_dir'], np.float32); md /= np.linalg.norm(md)
            cosm = np.clip(self.d @ md, -1, 1)
            ang = np.arccos(cosm)
            rad = math.radians(0.55)
            disc = np.clip((rad - ang) / (rad * 0.08) + 0.5, 0, 1)
            # faint maria texture
            tex = 0.88 + 0.12 * np.sin(ang * 900 + np.arctan2(self.d[..., 0] - md[0], self.d[..., 2] - md[2]) * 3)
            moon = disc[..., None] * tex[..., None] * np.array([0.95, 0.97, 1.0], np.float32) * r0 * 6.0
            glow = np.exp(-ang / math.radians(1.6))[..., None] * np.array([0.55, 0.62, 0.80], np.float32) * r0 * 0.08
            glow += np.exp(-ang / math.radians(7.0))[..., None] * np.array([0.35, 0.42, 0.60], np.float32) * r0 * 0.018
            moon = moon + glow
            self.moon_dir = md
        self._night = (grad.astype(np.float32), moon.astype(np.float32))
        return self._night

    def star_layer(self, t, alpha):
        if alpha <= 0.01:
            return 0.0
        layer = np.zeros((self.H, self.W), np.float32)
        r0 = self.ref0
        for (u, v, m, k) in self.star_list:
            tw = 0.75 + 0.25 * math.sin(2 * math.pi * (3 + k % 7) * t / LOOP + k * 1.7)
            iu, iv = int(u), int(v)
            fu, fv = u - iu, v - iv
            b = m * tw * 0.012 * r0
            layer[iv, iu] += b * (1 - fu) * (1 - fv); layer[iv, iu + 1] += b * fu * (1 - fv)
            layer[iv + 1, iu] += b * (1 - fu) * fv; layer[iv + 1, iu + 1] += b * fu * fv
        return (layer[..., None] * np.array([0.9, 0.95, 1.0], np.float32)) * alpha

    def frame_state(self, t, st):
        """General frame. st: sky (crop), night (0..1), lit, stars, moon, birds."""
        sky = st['sky']
        night = st.get('night', 0.0)
        if st.get('stars', 0) > 0 or st.get('moon', 0) > 0 or st.get('grad', 0) > 0:
            grad, moon = self.night_layers()
            sky = sky + grad * st.get('grad', 0.0) + moon * st.get('moon', 0.0) \
                + self.star_layer(t, st.get('stars', 0.0)) * (self.el > 0.02)[..., None]
        haze, ref = self.haze_ref(sky)
        env = self.clouds(t, sky, haze=haze, ref=ref, night=night)
        key = st.get('cache_key')
        if key is not None and getattr(self, '_land_key', None) == key:
            lnd, lm = self._land_state
        else:
            probe = np.full_like(env, -1.0)
            lnd = self.land(probe, t, haze=haze, ref=ref, lit_level=st.get('lit', 0.22), night=night)
            lm = (lnd[..., 0] >= 0)[..., None]
            if key is not None:
                self._land_key, self._land_state = key, (lnd, lm)
        env = np.where(lm, lnd, env)
        env = self.point_lights(env, t)
        env = self.birds(env, t, alpha=st.get('birds', 1.0))
        levels = [env]
        H, W = env.shape[:2]
        for k in range(1, 7):
            sig = 1.2 * (2 ** (k - 1)) * self.scale
            f = 1
            while sig / f > 5 and f < 8:
                f *= 2
            if f == 1:
                levels.append(cv2.GaussianBlur(env, (0, 0), sigmaX=sig * 0.15 + 0.3, sigmaY=sig))
            else:   # anisotropic blur on a vertically downsampled copy (fast)
                small = cv2.resize(env, (W, H // f), interpolation=cv2.INTER_AREA)
                small = cv2.GaussianBlur(small, (0, 0), sigmaX=sig * 0.15 + 0.3, sigmaY=sig / f)
                levels.append(cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR))
        self.haze = haze  # water body colour uses current haze
        ys, xs, col = self.water(levels, t)
        out = env.copy()
        out[ys, xs] = col
        full = np.zeros((self.Hf, self.Wf, 3), np.float32)
        full[self.y0:self.y1, self.x0:self.x1] = out
        # sun visibility (for interior sunlight): fraction of the brightest sky pixels not covered by land
        return full

    # ------------------------------------------------------------------ frame
    def frame(self, t):
        env = self.clouds(t, self.sky)
        if not hasattr(self, '_land_cache'):
            probe = np.full_like(env, -1.0)
            lnd = self.land(probe, t)
            self._land_mask = (lnd[..., 0] >= 0)[..., None]
            self._land_cache = np.where(self._land_mask, lnd, 0).astype(np.float32)
        env = np.where(self._land_mask, self._land_cache, env)
        env = self.point_lights(env, t)
        env = self.birds(env, t)
        levels = [env]
        for k in range(1, 7):
            sig = 1.2 * (2 ** (k - 1)) * self.scale
            levels.append(cv2.GaussianBlur(env, (0, 0), sigmaX=sig * 0.15 + 0.3, sigmaY=sig))
        ys, xs, col = self.water(levels, t)
        out = env.copy()
        out[ys, xs] = col
        full = np.zeros((self.Hf, self.Wf, 3), np.float32)
        full[self.y0:self.y1, self.x0:self.x1] = out
        return full
