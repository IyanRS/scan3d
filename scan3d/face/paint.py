"""Draws the head as each shot saw it: skin in that shot's own light, lids, eyes that look the right way, and the mouth.
Also measures the colours of the eyes and of the mouth from the fitted shots."""
import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch
from scipy.ndimage import distance_transform_edt

from ..facefit import Model, Pixels, expm, normals
from . import creases, eyelook, fine, fold, glint, lids
from . import teeth_shape as ts
from .common import (BALL, EPS, KP_LO, KP_UP, MP, State, T64, cu, enc, gl, label_in, lids_of, lin, photo)
from .gaze import axis, clear, clearest
from .lids import rig_of, with_lids
from .lips import labels, throat
from .shade import Blockers, smoother, solve, sphere
from .teeth_fit import smooth

GU, GV = 9, 9                                        # colour pattern of one tooth: across, and root to edge
# colours of an average mouth (linear RGB against the light on the skin) and how they darken inwards, as learn_mouth finds them
USUAL = np.r_[np.log(np.array([[.5, .45, .36], [.3, .12, .1], [.3, .13, .11], [.28, .12, .1], [.03, .012, .01]]) + EPS),
    np.repeat([[.35], [.5], [.3], [-.2], [-.1]], 3, 1)]
MCOL = ("tooth", "gum", "tongue", "palate", "deep")


def clip(u, z):
    """Points at picture position u (-1..1) and depth z, ready to be drawn with the nearest in front."""
    d = (z - z.min()) / (z.max() - z.min()) * 1.6 - .8
    return torch.stack([u[:, 0] * z, u[:, 1] * z, d * z, z], 1).contiguous()


class Painter:
    """The head of every shot of one tag, with skin map skin_<fit><skin>.npz. Runs without a map, or before the eyes are measured,
    for what only needs the shape."""
    EVEN = .25                                       # how much of the change of light over the face the eyes show

    def __init__(self, sub, tag, fit=None, skin="", lids=True):
        self.s = s = State(sub, tag)
        self.rig = rig_of(s)
        self.iris, self.apart, self.gaze, self.conf, self.eyes = 5.85, 0., np.zeros((s.N, 2)), np.zeros(s.N), np.zeros((s.N, 2), bool)
        self.glow = np.zeros((s.N, 2, 3))            # how much more light (log) an eye gets than the head's shape lets one think
        self.band = np.zeros((s.N, 2, 2, 3))         # how the shade of its lids differs from the usual, see eyelook.banded
        self.turn = np.zeros((s.N, 2, 2))            # what each eye is turned beside that (shot, eye, yaw and pitch)
        if (s.H / f"eyegaze_{tag}.npz").exists():
            z, g = np.load(s.H / "eyecal.npz"), np.load(s.H / f"eyegaze_{tag}.npz")
            self.iris, self.apart = float(z["mm"]), float(z["apart"])
            self.gaze, self.conf, self.eyes = g["gaze2" if "gaze2" in g else "gaze"], g["conf"], g["eyes"]
            self.turn = g["turn"] if "turn" in g else self.turn
            self.glow = g["glow"] if "glow" in g else self.glow
            self.band = g["band"] if "band" in g else self.band
        f = s.H / "eyecolour.npz"
        self.look = dict(np.load(f)) if f.exists() else None
        if self.look and "size" in self.look:
            self.iris = self.iris * float(self.look.pop("size"))
        if self.look and "edge" in self.look and s.V is None:
            self.rig.allow(self.look["edge"])
        self.M = M = Model(MP)
        f = s.H / f"eyelids_{tag}.npz"
        z = np.load(f) if f.exists() else {}
        self.seen = {e: z["ok" + e].all(1) if "ok" + e in z else np.zeros(s.N, bool) for e in "LR"}
        self.set_lids(lids_of(s) if lids else None)
        # how the lid's fold lies, see fold.place
        self.slip = {e: z["fold" + e] if "fold" + e in z else np.zeros((s.N, 3)) for e in "LR"}
        self.tex = cu(np.load(s.H / f"skin_{fit}{skin}.npz")["log"] if fit else np.zeros((8, 8, 3)))[None].contiguous()
        eye = (M.faces >= 3931).all(1)
        keep = M.use[M.faces].all(1) | eye
        self.fc0 = M.faces[keep].int().contiguous()  # the model's own faces, for shadows, and those that are drawn (see fine.py)
        (F, eye, _), (uv, uvf) = fine.mesh(), fine.uvs()
        self.fc, self.uv, self.uvf = cu(F).int().contiguous(), cu(uv), cu(uvf).int().contiguous()
        self.isey, self._finer = torch.tensor(eye, device="cuda"), (None,)
        k = np.load(s.H / "crop_skin.npz")
        o = {str(n): i for i, n in enumerate(k["names"])}
        self.mask = k["skin"][[o[n] for n in s.names]]

        self.creases = creases.load(s)
        f = s.H / f"lamps_{tag}.npz"
        self.lamps = dict(np.load(f)) if f.exists() else None

    def looks(self, i, e):
        """Which way eye e looks in shot i (head space)."""
        t = self.gaze[i] + self.turn[i, "LR".index(e)]
        return axis(t[0] + (self.apart / 2 if e == "L" else -self.apart / 2), t[1])

    def lamps_of(self, i, j):
        """The lamps mirrored in eye j of shot i: direction in the camera, area (mm2) and linear light of each."""
        if self.lamps is None:
            return []
        a = self.lamps["area"][i, j]
        return [(self.lamps["lamp"][i, j, l], a[l], self.lamps["rgb"][i, j, l]) for l in np.flatnonzero(np.nan_to_num(a) > 0)]

    def set_lids(self, c):
        """Moves the lids to settings c (None: as the head has them)."""
        self.lids = c
        gap = lambda e: (lambda u, l: (u - l)[:, 0] * 13.3)(*self.rig.lines(e, c[e], np.zeros(1)))
        self.shut = None if c is None else np.stack([(gap(e) < self.rig.closed) & self.seen[e] for e in "LR"], 1)
        # hardly open: with no iris to be seen it is most likely shut, and its lids have to be looked at
        self.narrow = None if c is None else np.stack([(gap(e) < self.rig.closed + 3) & self.seen[e] for e in "LR"], 1)
        self.P2 = self.s.P if c is None else with_lids(self.s, self.rig, c)
        self.C2 = self.s.cam(self.P2)
        self.nr = normals(torch.tensor(self.P2, device="cuda"), self.M.faces).float()

    def finer(self, i):
        """The drawn points of shot i: in head space, in the camera, and their normals."""
        if self._finer[0] is not self.P2 or self._finer[1] != i:
            P = cu(fine.posed(self.s, i, self.P2[i]))
            n = normals(P[None].double(), self.fc.long())[0].float()
            self._finer = self.P2, i, P, P @ cu(self.s.R[i]).T + cu(self.s.t[i]), n
        return self._finer[2:]

    def layers(self, i, box, size):
        """box (x0,y0,side) in crop pixels drawn at size px: skin colour, normals, which pixels are eye/skin."""
        s = self.s
        _, C, nr = self.finer(i)
        q = s.f[i] * C[:, :2] / C[:, 2:] + cu(s.pp[i])
        z = C[:, 2]
        u = (q + .5 - cu(box[:2])) / box[2] * 2 - 1
        z0, z1 = z.min(), z.max()
        cl = torch.stack([u[:, 0] * z, u[:, 1] * z, ((z - z0) / (z1 - z0) * 1.6 - .8) * z, z], 1)[None].contiguous()
        r, _ = dr.rasterize(gl(), cl, self.fc, (size, size))
        n, _ = dr.interpolate(nr[None].contiguous(), r, self.fc)
        uv, _ = dr.interpolate(self.uv[None].contiguous(), r, self.uvf)
        on = r[0, ..., 3] > 0
        ey = torch.zeros_like(on)
        ey[on] = self.isey[(r[0, ..., 3][on] - 1).long()]
        return dr.texture(self.tex, uv.contiguous(), filter_mode="linear")[0], torch.nn.functional.normalize(n[0],
            dim=-1), on, ey

    def points(self, i, box, size, V=None):
        """Where on the head (head space, m) each pixel of a drawing is; V: on this resting head instead,
        with the thickness of the lids at their edges."""
        P, C, _ = self.finer(i)
        q = self.s.f[i] * C[:, :2] / C[:, 2:] + cu(self.s.pp[i])
        z = C[:, 2]
        u = (q + .5 - cu(box[:2])) / box[2] * 2 - 1
        r, _ = dr.rasterize(gl(), clip(u, z)[None], self.fc, (size, size))
        return dr.interpolate((P if V is None else cu(fine.outside(V)))[None].contiguous(), r, self.fc)[0][0]

    def sun(self, i, im=None):
        """The light of shot i that the head can block: what blocks it, and the strength of each direction (see shade.py)."""
        n_ = 256
        im = self.s.native(i)[0] if im is None else im
        ph = cu(np.log(lin(cv2.resize(im, (n_, n_), interpolation=cv2.INTER_AREA)[..., ::-1] / 255.) + EPS))
        t, n, on, ey = self.layers(i, (0, 0, 512), n_)
        m = cv2.erode(cv2.resize(self.mask[i].astype(np.uint8), (n_, n_), interpolation=cv2.INTER_NEAREST), np.ones((3, 3)))
        ok = on & ~ey & torch.tensor(m > 0, device="cuda") & ((n @ cu(self.s.R[i][2])).abs() > .3)
        D = sphere()
        b = Blockers(cu(self.P2[i]), self.fc0, D)
        T = b.reach(self.points(i, (0, 0, 512), n_)[ok], n[ok])
        return b, solve(T[None], (ph - t)[ok][None].float(), torch.ones(1, len(T), device="cuda"), smoother(D), rounds=12)[0]

    def on_eyes(self, i, sh, sun):
        """Light sh (...,3, log) as it falls on eyeballs in shot i: they lie in sockets, wet and a little translucent, and are lit far
        more evenly than hard balls would be. Mostly the mean light of the face, therefore."""
        v = cu(self.P2[i])
        to = torch.nn.functional.normalize(cu(-self.s.R[i].T @ self.s.t[i]) - v, dim=1)
        ok = ((self.nr[i] * to).sum(1) > .3) & self.M.use
        mean = sun[0].shade(v[ok], self.nr[i][ok], sun[1]).mean(0)
        return mean + self.EVEN * (sh - mean)

    def light(self, i, im=None):
        s = self.s
        N = 512
        im = s.native(i)[0] if im is None else im
        ph = cu(np.log(lin(cv2.resize(im, (N, N), interpolation=cv2.INTER_AREA)[..., ::-1] / 255.) + EPS))
        t, n, on, ey = self.layers(i, (0, 0, 512), N)
        ok = on & ~ey & torch.tensor(cv2.erode(self.mask[i].astype(np.uint8), np.ones((5, 5))) > 0, device="cuda")
        B = Pixels.shading_basis(n)[ok][::3]
        l = (ph - t)[ok][::3]
        w = torch.ones(len(B), device="cuda")
        for _ in range(10):
            c = torch.linalg.solve((B * w[:, None]).T @ B + torch.eye(16, device="cuda") * 2e-2 * w.sum(),
                (B * w[:, None]).T @ l)
            w = 1 / (1 + ((l - B @ c).pow(2).mean(1).sqrt() / .25) ** 2)
        return c

    def eye_maps(self, i, e, box, size):
        """For pixels of a drawing: angle from the pupil's axis, direction of the eyeball, depth below the upper lid and above the
        lower lid in mm. Off the eyeball the angle is 2 and the rest 0."""
        s = self.s
        c = self.C2[i, BALL[e][0]:BALL[e][1]].mean(0)
        g = (np.arange(size) + .5) / size * box[2] - .5
        an, n, du, dl = np.full((size, size), 2.), np.zeros((size, size, 3)), np.zeros((size, size)), np.zeros((size, size))
        # only the part of the picture that the eyeball can fall in
        q, rad = s.f[i] * c[:2] / c[2] + s.pp[i], 1.1 * s.f[i] * self.rig.e[e]["r0"] / (c[2] - self.rig.e[e]["r0"]) + 1
        a, b = (slice(*np.searchsorted(g + box[k], [q[k] - rad, q[k] + rad])) for k in (0, 1))
        if a.start < a.stop and b.start < b.stop:
            an[b, a], n[b, a], du[b, a], dl[b, a] = self.ball_maps(i, e, c, *np.meshgrid(g[a] + box[0], g[b] + box[1]))
        return an, n, du, dl

    def ball_maps(self, i, e, c, xx, yy):
        s = self.s
        ray = np.stack([(xx - s.pp[i, 0]) / s.f[i], (yy - s.pp[i, 1]) / s.f[i], np.ones_like(xx)], 2)
        ray /= np.linalg.norm(ray, axis=2, keepdims=True)
        r0 = self.rig.e[e]["r0"]
        bq = ray @ c
        D = bq ** 2 - c @ c + r0 ** 2
        X = ray * (bq - np.sqrt(np.maximum(D, 0)))[..., None] - c
        n = X / r0 @ s.R[i]
        ax = self.looks(i, e)
        an = np.arccos(np.clip(n @ ax, -1, 1))
        an[D <= 0] = 2
        b = n @ self.rig.e[e]["B"].T
        h = np.arctan2(b[..., 1], b[..., 2])
        x = b[..., 0] * r0
        L = self.lids[e]
        u, l = self.rig.lines(e, L[i:i + 1], x.ravel())
        return an, n, (u.reshape(x.shape) - h) * r0 * 1e3, (h - l.reshape(x.shape)) * r0 * 1e3

    def draw(self, i, box, size, c, ss=3, sun=None):
        """The head with its eyes in light c (from light), BGR picture of box at size pixels. sun (from sun): light that the head can
        block, used for skin and eyes in place of c."""
        N = size * ss
        t, n, on, ey = self.layers(i, box, N)
        n, dark = creases.lay(self, i, box, N, n, on)
        B = Pixels.shading_basis(n)
        t = t - dark[..., None]
        spots = []
        for e in "LR":
            if self.look is None:
                continue
            du = self.eye_maps(i, e, box, N)[2]
            g = np.zeros((N, N, 3))
            for lamp, area, rgb in self.lamps_of(i, "LR".index(e)):
                at = (np.arange(N) + .5) / N * box[2] - .5
                g += glint.disc(self, i, e, lamp, area, *np.meshgrid(at + box[0], at + box[1]))[..., None] * rgb
            g *= np.clip(du / .5, 0, 1)[..., None]
            spots.append((e, cu(g)))
        sh = (B @ c).to(t.dtype)
        if sun is not None:
            at = self.points(i, box, N)[on]
            v = torch.nn.functional.normalize(cu(-self.s.R[i].T @ self.s.t[i]) - at, dim=1)
            away = (n[on] * v).sum(1) < -.2          # the back of the skin: the hollow head seen through the mouth is dark
            c_ = cu(np.stack([self.P2[i, slice(*BALL[e])].mean(0) for e in "LR"]))
            socket = away & (torch.cdist(at, c_).min(1)[0] < .02)       # beside an eyeball it is flesh, lit from the front
            gap = torch.zeros_like(on)
            gap[on] = away & ~socket
            nf = torch.where(socket[:, None], -n[on], n[on])
            sh[on] = torch.where((away & ~socket)[:, None], -4., sun[0].shade(at, nf, sun[1])).to(t.dtype)
            sh[ey] = self.on_eyes(i, sh[ey], sun).to(t.dtype)
            for e in "LR" if self.look else "":
                fold.lay(self, i, e, box, N, t, sh, n, on, ey, sun)
        x = ((t + sh).exp() - EPS).clamp_min(1e-4)
        for e, g in spots:
            k = torch.tensor(eyelook.paint(self, i, e, box, N, x, sh, on, ey, self.look), device="cuda")
            X = x.reshape(-1, 3)
            X[k] += g.to(x.dtype).reshape(-1, 3)[k]
            if sun is not None:
                bare = ey.clone()                    # eyeball that the ray meets at its very edge has no place on it
                bare.view(-1)[k] = False
                hole = gap | bare
                hole.view(-1)[k] = False
                self.close(i, e, box, N, x, on, hole)
        x = x.clamp(0, 1) * on[..., None]
        x = torch.nn.functional.avg_pool2d(x.permute(2, 0, 1)[None], ss)[0].permute(1, 2, 0)
        return (enc(x.cpu().numpy()) * 255).clip(0, 255).astype(np.uint8)[..., ::-1].copy()


    def close(self, i, e, box, N, x, on, gap):
        """Where a gap between eyeball and lid lets one see into the hollow head, the picture x gets the flesh beside it. In place."""
        c = self.C2[i, slice(*BALL[e])].mean(0)
        r = 1.5 * self.s.f[i] * self.rig.e[e]["r0"] / c[2]
        c = self.s.f[i] * c[:2] / c[2] + self.s.pp[i]
        a, b = (slice(*np.clip(((c[k] + np.array([-r, r]) + .5 - box[k]) / box[2] * N).astype(int), 0, N)) for k in (0, 1))
        m = (gap | ~on)[b, a].cpu().numpy()
        hole = gap[b, a].cpu().numpy()
        if hole.any() and not m.all():
            at = distance_transform_edt(m, return_distances=False, return_indices=True)[:, hole]
            y, z = (torch.tensor(v, device="cuda") for v in np.nonzero(hole))
            v = x[b, a]
            v[y, z] = v[torch.tensor(at[0], device="cuda"), torch.tensor(at[1], device="cuda")]


class Mouth(Painter):
    """The same with teeth, gums, tongue and the dark behind them."""
    SHINE = .05, .2                                  # highlight of the teeth: strength, and how far it spreads (1 - cosine)
    GAP = 2., 2.                                     # how much darker a tooth is per mm it lies behind its neighbours; within what mm
    SHADE = .45                                      # how much of the change of light over the skin the teeth show

    def __init__(self, sub, tag, fit, skin, teeth="teethfit.npz", **k):
        super().__init__(sub, tag, fit, skin, **k)
        s = self.s
        E = s.mouth()
        z = np.load(s.H / "mouthfit.npz")
        q = np.load(s.H / teeth)
        self.V, self.F, self.K, self.W, self.J = ts.full(q["p"], q["d"], q["g"])
        j = E["jaw"].copy()
        tn = z["turn_" + tag]
        j[:, 0] += np.radians(tn[:, 0])
        x = np.tile(np.median(q["x_fit"], 0), (len(tn), 1))
        x[q["ids_" + tag]] = q["x_" + tag]
        tu = expm(T64(np.radians(x[:, 3:6]))).cpu().numpy()
        tl = expm(T64(np.radians(x[:, 9:12]))).cpu().numpy()
        self.Ru, self.Rl, self.su, self.sl = tu, tl, x[:, :3] * 1e-3, x[:, 6:9] * 1e-3
        self.pv = self.V[(self.K == 0) & ~self.J].mean(0)
        self.pl = self.V[(self.K == 0) & self.J].mean(0)
        with torch.no_grad():
            rel = ts.crowns(ts.t_(q["d"]))[3].cpu().numpy().reshape(28, -1)
            rel = np.c_[rel, np.zeros(28)]
            hv = np.r_[np.repeat(np.linspace(0, 1, ts.NV + 1), ts.NU), 1.]
            self.tu = np.zeros((len(self.V), 2))
            k_ = self.K == 0
            o_ = self.W[k_]
            w_ = np.concatenate([np.arange((o_ == a).sum()) for a in np.unique(o_)])
            self.tu[k_] = np.c_[rel[o_, w_], hv[w_]]
        self.Rj = expm(T64(j)).cpu().numpy()
        self.Jt, self.slide = E["J"], E["slide"]
        f = s.H / "mouthcolour.npz"
        self.mc = dict(np.load(f)) if f.exists() else None
        self.Fm = torch.tensor(self.F, dtype=torch.int32, device="cuda").contiguous()
        self.Fh, self.inn, self.sock = fine.skin()[0], *(torch.tensor(v, device="cuda") for v in fine.mouth_faces())
        lp = np.r_[self.M.lips[0].cpu().numpy(), self.M.lips[1].cpu().numpy()]
        self.lipids = lp
        self.lipz = s.X[lp][:, 2].max()

    def mouth(self, i, box, N):
        """What shows inside the lips: kind of tissue (-1 none, 4 the dark behind everything), normal, how far behind the lips
        (mm), tooth number."""
        s = self.s
        behind = throat(T64(self.P2[i:i + 1]))[0].cpu().numpy()
        v = self.V.copy()
        v[self.J] = (((v[self.J] - self.pl) @ self.Rl[i].T + self.pl + self.sl[i]) - self.Jt) @ self.Rj[i].T + self.Jt + self.slide[i]
        v[~self.J] = (v[~self.J] - self.pv) @ self.Ru[i].T + self.pv + self.su[i]

        def cast(P, F, extra):
            C = P if torch.is_tensor(P) else cu(P @ s.R[i].T + s.t[i])
            q = s.f[i] * C[:, :2] / C[:, 2:] + cu(s.pp[i])
            z = C[:, 2]
            u = (q + .5 - cu(box[:2])) / box[2] * 2 - 1
            z0, z1 = z.min(), z.max()
            r, _ = dr.rasterize(gl(),
                torch.stack([u[:, 0] * z, u[:, 1] * z, ((z - z0) / (z1 - z0) * 1.6 - .8) * z, z],
                1)[None].contiguous(), F, (N, N))
            o, _ = dr.interpolate(torch.cat([z[:, None], extra], 1)[None].contiguous(), r, F)
            return r[0], o[0]
        P, C, _ = self.finer(i)
        r, o = cast(C, self.Fh, P)
        t = r[..., 3].long() - 1
        opn = (t >= 0) & self.inn[t.clamp_min(0)]
        x0, y0, sd = self.mbox(i, 90)                # near the lips only: beside an eyeball one can see it too
        g = (torch.arange(N, device="cuda") + .5) / N * box[2] - .5
        opn &= ((g + box[0] - x0 - sd / 2).abs() < sd / 2)[None] & ((g + box[1] - y0 - sd / 2).abs() < sd / 2)[:, None]
        deep = opn & self.sock[t.clamp_min(0)]
        zl = torch.where(deep, 9., o[..., 0])
        fn = np.cross(v[self.F[:, 1]] - v[self.F[:, 0]], v[self.F[:, 2]] - v[self.F[:, 0]])
        n = np.zeros_like(v)
        for j in range(3):
            np.add.at(n, self.F[:, j], fn)
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        view = (v @ s.R[i].T + s.t[i]) @ s.R[i]
        n *= -np.sign((n * view).sum(1, keepdims=True))
        r2, o2 = cast(v, self.Fm, torch.cat([cu(n), self.sees(i, v)[:, None], cu(self.tu)], 1))
        self.tuv = o2[..., 5:7]
        far = float(self.sees(i, behind[64:96].mean(0, keepdims=True))[0])
        t2 = r2[..., 3].long() - 1
        w = opn & (t2 >= 0) & (o2[..., 0] < zl)
        K = torch.tensor(self.K, device="cuda")[self.Fm[t2.clamp_min(0)][..., 0].long()]
        W = torch.tensor(self.W, device="cuda")[self.Fm[t2.clamp_min(0)][..., 0].long()]
        kind = torch.where(w, K, torch.where(deep, 4, -1))
        back = torch.where(w, o2[..., 4], torch.where(deep, far, 0.))
        return kind, torch.nn.functional.normalize(o2[..., 1:4], dim=-1), back.clamp_min(0), torch.where(w, W,
            -1), opn, o[..., 3]

    def sees(self, i, v):
        """How much of the open mouth each point inside sees, as a share of half the sky: the light the lips let in. v (n,3) head space."""
        P = self.P2[i]
        u, l = self.M.lips
        u, l = u.cpu().numpy(), l.cpu().numpy()
        x = self.s.X[u, 0]
        at = np.linspace(-.022, .022, 15)
        f = lambda ids: np.stack([np.interp(at, x[np.argsort(x)], np.convolve(np.pad(P[ids][np.argsort(x), j], 3,
            mode="edge"), np.ones(7) / 7, "valid")) for j in range(3)], 1)
        U, D = f(u), f(l)
        gap = np.maximum(U[:, 1] - D[:, 1], 0)
        m = (U + D) / 2
        U = np.c_[m[:, 0], m[:, 1] + gap / 2, m[:, 2]]
        D = np.c_[m[:, 0], m[:, 1] - gap / 2, m[:, 2]]
        T = [(U[k], D[k], U[k + 1]) for k in range(14)] + [(U[k + 1], D[k], D[k + 1]) for k in range(14)]
        V = cu(v)
        W = torch.zeros(len(V), device="cuda")
        for a, b, c in T:
            a, b, c = (cu(q)[None] - V for q in (a, b, c))
            la, lb, lc = (q.norm(dim=1).clamp_min(1e-5) for q in (a, b, c))
            W += 2 * torch.atan2((a * torch.linalg.cross(b, c)).sum(1).abs(), la * lb * lc + (a * b).sum(1) * lc
                + (b * c).sum(1) * la + (c * a).sum(1) * lb)
        ahead = (V[:, 2] - float(m[7, 2])) * 1e3
        return torch.maximum((W / 6.283).clamp(0, 1), (ahead / 3).clamp(0, 1))

    def shade_in(self, i, opn, N, box):
        """How much of the light the lips let in: darker right under the upper lip and towards the corners (distance to the rim of
        the opening, mm)."""
        a = opn.cpu().numpy().astype(np.uint8)
        return cu(cv2.distanceTransform(np.pad(a, 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * box[2] / N * self.s.mm("L")[i])

    def basis(self, kind, back, rim, W):
        """What the measured log colour of mouth tissue may depend on: tissue, depth behind the lips, closeness to the lips."""
        o = [(kind == j).float() for j in range(5)]
        d = torch.log(back.clamp(0, 1) + .02)
        return torch.stack(o + [torch.where(kind == 0, d, 0.), torch.where((kind > 0) & (kind < 4), d,
            0.), torch.where(kind == 4, d, 0.), torch.where(kind < 4, torch.exp(-rim / 1.5), 0.), ((kind == 0)
            & (W >= 14)).float()], -1)

    def tooth_look(self, W, T):
        """Each tooth's own colour pattern (log), read by tooth number and place on its face."""
        g = cu(T).permute(0, 3, 1, 2)
        X = self.tuv[..., 0].clamp(-1, 1), self.tuv[..., 1] * 2 - 1
        q = torch.stack(X, -1)
        out = torch.zeros(*W.shape, 3, device="cuda")
        for t in torch.unique(W[W >= 0]).tolist():
            m = W == t
            out[m] = torch.nn.functional.grid_sample(g[t:t + 1], q[m][None, None].float(), align_corners=True,
                padding_mode="border")[0, :, 0].T.to(out.dtype)
        return out

    def paint(self, i, box, size, c, ss=3, **k):
        """The head with eyes, then the mouth over it."""
        x = self.draw(i, box, size, c, ss=ss, **k)
        N = size * ss
        kind, n, back, W, opn, _ = self.mouth(i, box, N)
        if int((kind >= 0).sum()) < 9:
            return x
        rim = self.shade_in(i, opn, N, box)
        v = self.basis(kind, back, rim, W) @ cu(self.mc["coef"])
        sh = Pixels.shading_basis(n) @ c
        amb = sh.mean() if (kind == 0).sum() < 9 else sh[kind == 0].mean(0)
        sh = torch.where((kind == 0)[..., None], amb + (sh - amb) * self.SHADE, torch.where((kind == 4)[..., None], amb,
            amb + (sh - amb) * .5))
        L = v + sh
        if self.GAP[0]:
            t, mm = (kind == 0).float()[None, None], box[2] / N * self.s.mm("L")[i]
            near = lambda x: smooth(x, self.GAP[1] / mm)
            deep = back.float() * t[0, 0] - (near(back.float() * t) / near(t).clamp_min(.05))[0, 0]
            L = L - (self.GAP[0] * deep.clamp(0, 1.5) * t[0, 0])[..., None]
        g = cu(self.s.R[i].T @ np.array([0, 0, -1.]))
        face = (n @ g).clamp(0, 1)
        L = L + torch.where(kind == 0, .25 * (face - .85).clamp(-.6, .15), 0.)[..., None]
        L = L + (torch.where((kind == 0)[..., None], self.tooth_look(torch.where(kind == 0, W, -1),
            self.mc["tex"]).to(L.dtype), 0.) if "tex" in self.mc else 0)
        col = (L.exp() - EPS).clamp(0, 1)
        wet = .05 * torch.exp(-(1 - face) / .012)
        spec = torch.where(kind == 0, self.SHINE[0] * torch.exp(-(1 - face) / self.SHINE[1]), torch.where((kind > 0) & (kind < 4),
            wet, 0.)) * amb.mean().exp().clamp(0, 2)
        col = (col + spec[..., None]).clamp(0, 1)
        m = (kind >= 0).float()[None, None]
        a = torch.nn.functional.avg_pool2d(m, ss)[0, 0]
        y = torch.nn.functional.avg_pool2d((col * m[0, 0, ..., None]).permute(2, 0, 1)[None], ss)[0].permute(1, 2, 0)
        base = cu(lin(x[..., ::-1].astype(float) / 255))
        out = base * (1 - a[..., None]) + y
        return (enc(out.cpu().numpy()) * 255).clip(0, 255).astype(np.uint8)[..., ::-1].copy()

    def mbox(self, i, wide=70):
        q = self.s.f[i] * self.C2[i, self.lipids, :2] / self.C2[i, self.lipids, 2:] + self.s.pp[i]
        c = q.mean(0)
        sd = wide / self.s.mm("L")[i]
        return (c[0] - sd / 2, c[1] - sd / 2, sd)


def learn_eyes(sub, fit, skin):
    """eyecolour.npz: the look of eyes and lids (see eyelook.py) from the fitted shots, each lined up with it; then the eyes of the
    unseen shots lined up with that look. Lids and gaze go into eyelids_*.npz and eyegaze_*.npz beside the first ones."""
    look, size = None, 1.
    for tag in ("fit", "held"):
        p = Painter(sub, tag, fit, skin)
        s = p.s
        p.iris = float(np.load(s.H / "eyecal.npz")["mm"]) * size
        first = np.load(s.H / f"eyegaze_{tag}.npz")
        p.gaze = first["gaze"].copy()
        p.rig.allow(np.zeros((2, 4)))
        z = np.load(s.H / f"eyelids_{tag}.npz")
        p.set_lids({e: z[e] for e in "LR"})          # start from the landmarks however often this is run
        c, _, _ = lids.solve(s, p.rig, lids.own_bend(s.H))
        ok = clear(s, p.conf, p.eyes, .5) | (tag == "held")      # a rough gaze will do: it is found again here
        ok[clearest(p.conf, p.eyes)] = True
        use = [(i, e) for i in range(s.N) for j, e in enumerate("LR") if s.face(e)[i] > .45
            and (ok[i] and p.eyes[i, j] or p.shut[i, j] or p.narrow[i, j] and not p.eyes[i, j])]
        if not use:
            print(f"{tag}: no eye shows well enough to learn from")
            look = look or eyelook.start()
            continue
        P = eyelook.Patches(p, use, c)
        look, c2, g2, shift, _ = eyelook.line_up(P, look or eyelook.start(), free=tag == "fit", say=f"{tag}: ")
        own = eyelook.own_colours(P, c2, g2, shift) if tag == "fit" else None
        if own:                                      # then shade and lids once more, around the right colours
            size = own[1]
            p.iris *= size
            look, c2, g2, shift, _ = eyelook.line_up(P, look, steps=150, say=f"{tag}, own colours: ", known=own[0])
        # now where the photos really have them, and with that the shade right at the edges of the lids
        look, c2, g2, _, _ = eyelook.line_up(P, look, free=tag == "fit", steps=150, say=f"{tag}, in place: ", known=look["rad"],
            still=eyelook.settled(P, c2, g2, shift))
        glow = P.glow.cpu().numpy()
        if tag == "fit":                             # what sharp eyes all have more of is their colour, not their light
            common = eyelook.middle(glow, (P.sharp ** 4 * P.sure).cpu().numpy())
            look["rad"], glow = look["rad"] + common, glow - common
        p.glow[:], p.band[:] = 0, 0
        for a, (i, e) in enumerate(use):
            c[e][i] = c2[a]
        p.gaze[P.shot] = g2
        p.turn[:] = np.array([1, -1])[:, None] * look["axes"]
        for a, (i, e) in enumerate(use):
            j = "LR".index(e)
            p.turn[i, j], p.glow[i, j], p.band[i, j] = P.turn[a].cpu().numpy(), glow[a], P.band[a].cpu().numpy()
        aim(p, c)
        c = lids.blinked(p.rig, lids.corrected(p, c))
        for f, v in ((f"eyelids_{tag}.npz", dict(L2=c["L"], R2=c["R"])),
                (f"eyegaze_{tag}.npz", dict(gaze2=p.gaze, turn=p.turn, glow=p.glow, band=p.band))):
            z = dict(np.load(s.H / f))
            np.savez(s.H / f, **{**z, **v})
    np.savez(s.H / "eyecolour.npz", **look, size=size)
    for tag in ("fit", "held"):
        p = Painter(sub, tag, fit, skin)
        look, slip = fold.learn(p, look, tag, free=tag == "fit")
        f = s.H / f"eyelids_{tag}.npz"
        np.savez(f, **{**dict(np.load(f)), **{"fold" + e: v for e, v in slip.items()}})
    v = np.exp(look["rad"])
    print("colours, linear RGB: pupil", v[0].round(3), "iris", v[4].round(3), "white", v[8].round(3))
    np.savez(s.H / "eyecolour.npz", **look, size=size)
    for tag in ("fit", "held"):
        glint.save(Painter(sub, tag, fit, skin), tag)


def aim(p, c):
    """Puts the lid lines of settings c in place of the landmarks of p.s; closed eyes get none, as nothing of them should show."""
    s = p.s
    for e in "LR":
        g = p.rig.e[e]
        x = np.linspace(*g["span"], 19)[1:-1]
        for part, (ids, y) in enumerate(zip((KP_UP[e], KP_LO[e]), p.rig.lines(e, c[e], x))):
            r = g["rl"][part]
            z = np.sqrt(np.maximum(r * r - x * x, 0))
            v = np.stack([np.broadcast_to(x, y.shape), z * np.sin(y), z * np.cos(y)], 2) @ g["B"] + s.ball(e)[:, None]
            s.kp[:, ids, :2] = s.pix(s.cam(v))
            s.kp[:, ids, 2] = ~p.shut[:, "LR".index(e)][:, None]
            s.noise[:, ids] = 0


def learn_mouth(sub, fit, skin):
    """mouthcolour.npz: colour of each kind of tissue, how it darkens with depth, and each tooth's own pattern."""
    p = Mouth(sub, "fit", fit, skin)
    s = p.s
    E = s.mouth()
    LAB, _ = labels(s)
    Bs, Ls, Fr, Tx = [], [], [], []
    for i in np.flatnonzero(E["lips_ok"]):
        l0 = LAB[i]
        if np.isin(l0, (26, 27, 28)).sum() * s.mm("L")[i] ** 2 < 30 or s.native(i)[1] / s.mm("L")[i] < .9:
            continue
        im, k = s.native(i)
        c = p.light(i, im)
        bx = p.mbox(i)
        N = 160
        kind, n, back, W, opn, _ = p.mouth(i, bx, N)
        l = label_in(l0, bx, N)
        ph = np.log(lin(photo(im, k, bx, N)[..., ::-1] / 255.) + EPS)
        lab = torch.tensor(l.astype(int), device="cuda")
        hull = np.isin(l, (24, 25, 26, 27, 28)).astype(np.uint8)
        cs, _ = cv2.findContours(hull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        h = np.zeros_like(hull)
        cv2.drawContours(h, [cv2.convexHull(np.concatenate(cs))], -1, 1, -1) if cs else None
        h = torch.tensor(h > 0, device="cuda")
        lum = cu(ph.mean(2))
        er = lambda m: -torch.nn.functional.max_pool2d(-m.float()[None, None], 3, 1, 1)[0, 0] > .5
        use = torch.zeros_like(kind, dtype=torch.bool)
        T = er(kind == 0) & ((lab == 27) | (lab == 26))
        D = er(kind == 4) & h & ~((lab == 24) | (lab == 25))
        O = er((kind > 0) & (kind < 4)) & h & ((lab == 28) | (lab == 27) | (lab == 26))
        # drawn tooth that misses the real one is dark: keep the bright part
        if T.sum() > 20:
            use |= T
        if D.sum() > 20:
            use |= D & (lum < lum[D].quantile(.6))
        if O.sum() > 20:
            use |= O
        if use.sum() < 60:
            continue
        nn_ = Pixels.shading_basis(n) @ c
        amb = nn_[kind == 0].mean(0) if (kind == 0).sum() > 9 else nn_[kind >= 0].mean(0)
        r = p.shade_in(i, opn, N, bx)
        Bs.append(p.basis(kind, back, r, W)[use])
        Ls.append((cu(ph) - amb)[use])
        Fr.append(torch.full((int(use.sum()),), len(Fr), device="cuda"))
        g_ = cu(s.R[i].T @ np.array([0, 0, -1.]))
        fc = (n @ g_).clamp(0, 1)
        t_ = (kind == 0) & er(kind == 0) & (lab != 24) & (lab != 25) & h
        Tx.append((W[t_], p.tuv[t_], (cu(ph) - amb - (nn_ - amb) * .45 - .25 * (fc - .85).clamp(-.6,
            .15)[..., None])[t_], p.basis(kind, back, r, W)[t_], min(k / s.mm("L")[i], 3.)))
    if not Bs:
        print("the inside of the mouth never shows clearly: usual colours instead")
        np.savez(s.H / "mouthcolour.npz", coef=USUAL, tex=np.zeros((28, GV, GU, 3)))
        return
    B, L, G = torch.cat(Bs), torch.cat(Ls), torch.cat(Fr)
    n_ = torch.bincount(G).float()
    w0 = (1 / n_[G])
    w = w0.clone()
    off = torch.zeros(len(n_), 3, device="cuda")
    for _ in range(30):
        y = L - off[G]
        c_ = torch.linalg.solve((B * w[:, None]).T @ B + torch.diag(cu([1e-3] * 5 + [.02] * 5)),
            (B * w[:, None]).T @ y)
        e = L - B @ c_
        o_ = torch.zeros_like(off).index_add_(0, G, e * w[:, None]) / (torch.zeros(len(n_),
            device="cuda").index_add_(0, G, w)[:, None] + .35)
        off = o_ - o_.mean(0)
        w = w0 / (1 + ((e - off[G]).pow(2).mean(1).sqrt() / .4) ** 2)
    co = c_.cpu().numpy()
    print("frames", len(n_), "pixels", len(B), "typical miss, log",
        float((L - B @ c_ - off[G]).abs().median()).__round__(3), "| light in the mouth differs between shots by",
        float(off.mean(1).std()).__round__(2))
    for j, t in enumerate(MCOL):
        print(f"  {t:7s} linear RGB {np.round(np.exp(co[j]) - EPS, 3)}  from {int((B[:, j] > 0).sum())} pixels")
    print("  light let in, power: teeth", co[5].round(2), "soft parts", co[6].round(2), "deep", co[7].round(2),
        "| at the lips", co[8].round(2), "| lower row", co[9].round(2))
    A = torch.zeros(28 * GV * GU, 3, dtype=torch.float64, device="cuda")
    M_ = torch.zeros(28 * GV * GU, dtype=torch.float64, device="cuda")
    # what is left on each tooth after the shot's own brightness
    for W_, uv, y, b_, q in Tx:
        if len(W_) < 40:
            continue
        e = (y - b_ @ c_).double()
        e = e - e.median(0).values
        w_ = q ** 2 / (1 + (e.mean(1) / .5) ** 2)
        a = ((uv[:, 0].clamp(-1, 1) + 1) / 2 * (GU - 1)).double()
        b = (uv[:, 1].clamp(0, 1) * (GV - 1)).double()
        for da in (0, 1):
            for db in (0, 1):
                ia, ib = (a.floor() + da).clamp(0, GU - 1), (b.floor() + db).clamp(0, GV - 1)
                f = (1 - (a - ia).abs()).clamp_min(0) * (1 - (b - ib).abs()).clamp_min(0) * w_ * 100 / len(W_)
                ix = (W_ * GV * GU + ib.long() * GU + ia.long())
                A.index_add_(0, ix, e * f[:, None])
                M_.index_add_(0, ix, f)
    A, M_ = A.reshape(28, GV, GU, 3).cpu().numpy(), M_.reshape(28, GV, GU).cpu().numpy()
    S_ = lambda x: cv2.GaussianBlur(x, (0, 0), .6)
    mean = A[:14].sum((0,)) / (M_[:14].sum(0)[..., None] + 1), A[14:].sum((0,)) / (M_[14:].sum(0)[..., None] + 1)
    T = np.zeros((28, GV, GU, 3))
    lam = 25.
    # little seen: the pattern shared by the row
    for t in range(28):
        T[t] = (S_(A[t]) + lam * mean[t // 14]) / (S_(M_[t])[..., None] + lam)
    print("  tooth pattern, log: spread", T.std().round(3), "| seen", (M_.sum((1, 2)) / 10).round(0).astype(int))
    np.savez(s.H / "mouthcolour.npz", coef=co, tex=T)
