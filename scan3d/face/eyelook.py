"""How eyes look, measured in places that move with the lids: colour from the pupil out to the white, how it darkens under each lid
and towards the corners, and what the skin of the lids shows (lash line, fold) at each distance from its edge, open and closed.
Both eyes share one look, mirrored."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

from . import fine
from .common import BALL, CURVE, EPS, KP_LO, KP_UP, cu, lin

RAD = np.array([0, .3, .45, .6, .8, .92, 1.02, 1.1, 1.3, 2.6])           # 1 = edge of the iris
UNDER = np.array([0, .4, .8, 1.3, 2, 3, 4.5, 7])                          # mm below the upper lid
OVER = np.array([0, .4, .8, 1.5, 3])                                      # mm above the lower lid
ALONG = np.array([-1, -.8, -.55, -.25, 0, .25, .55, .8, 1])               # inner to outer corner
LIDS = np.array([-1.4, -1.15, -1, -.8, -.55, -.25, 0, .25, .55, .8, 1, 1.15, 1.4])   # the same for lid skin, which goes on past them
WET = np.array([-.3, -.7, -.7])                   # log: the pink in the very inner corner, against the white
SLOPE = .35, .1                                   # and how much it drops on its way, past the inner and the outer one
PAST = 5.                                         # mm that the line where the lids meet runs on past the corners
AWAY = np.array([.3, 1., 1.7, 2.6, 3.6, 4.8, 6.2, 8, 10.5])               # mm of skin from the edge of the lid; the rim is like its edge
NARROW = 1.                                       # mm more than shut: eyes that landmarks have up to this open are tried shut as well
OPEN = np.array([.5, 4., 10.])                                            # mm between the lids
DARK = .012                                       # colour of a closed eye's lash line
RIM = 1.5                                         # mm: skin nearer the edge than this takes its bare colour from beyond it
ROLLS = .2                                        # mm: a rim rolls in towards the eyeball, but in photos it lies hardly past its edge
SPREAD = .8                                       # mm: over how much of it that colour is smoothed
WIDE = 1.2                                        # log: the misfit that still pulls fully when lining up starts
REACHED = 8                                       # pixels of a patch over which it may be blurred
LAND, ALIKE = .4, .8                              # mm: how far landmarks stray from a lid's edge, by chance and always alike
HOLD = .15                                        # mm: the same where the shade beside it is found too, which would push it about
FIRST = .15                                       # radians: how far off the first gaze may be: in blurred eyes it takes shade for iris
OWN, AXES = .05, .15                              # radians: how far an eye is turned from where both look, in one shot and always
CLEAR, SPOT = (.3, .5), .2                        # how well a disc fits that is no iris, and that surely is one; mm it is then good to
GLOW, TINT = .5, .2                               # log: how much light on an eye differs from what is thought, and its colour
BAND = np.array([.5, .3, .3])                     # log: how much wider, wider outwards, and stronger that band is by turns
PLACE = .1                                        # radians: the same in photos that stay where they are, if the head is a mm off
BEST = 5                                          # eyes that set the scale of how much each one says
REACH = 9.                                                                # mm of lid skin that is drawn this way


def lid_edges(rig, e):
    """The edges of both lids of eye e as dense chains of points on the head at rest (2,M,3), corners shared. Past the corners they run
    on over the skin as one line, as the crease does that is there."""
    if e in getattr(rig, "edges", {}):
        return rig.edges[e]
    X, (up, lo) = rig.X, CURVE[e]
    a, b = (X[up[0]] + X[lo[0]]) / 2, (X[up[-1]] + X[lo[-1]]) / 2
    out = []
    for c in (up, lo):
        q = np.vstack([a, X[list(c)], b])
        t = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]
        out.append(np.stack([np.interp(np.linspace(0, t[-1], 160), t, q[:, k]) for k in range(3)], 1))
    out = np.stack(out)
    c, B = X[slice(*BALL[e])].mean(0), rig.e[e]["B"]
    skin = (fine.rest(X) - c) @ B.T
    skin = skin[(np.linalg.norm(skin, axis=1) < .04) & (skin[:, 2] > 0)]
    tree, more = cKDTree(skin[:, :2]), []
    for end in (0, -1):
        q = (out[:, end].mean(0) - c) @ B.T
        d = np.array([np.sign(q[0]), -SLOPE[int(q[0] * np.sign(B[0, 0]) * (1 if e == "L" else -1) > 0)]])
        t = np.linspace(0, PAST, 41)[1:] * 1e-3
        q = np.c_[q[:2] + t[:, None] * d / np.linalg.norm(d), np.full(40, q[2])]
        for k, near in enumerate(tree.query_ball_point(q[:, :2], 1e-3)):       # on the skin that is in front
            q[k, 2] = skin[near, 2].max() if near else q[k - 1, 2]
        q = q @ B + c
        more.append(np.repeat((q[::-1] if end == 0 else q)[None], 2, 0))
    rig.edges = {**getattr(rig, "edges", {}), e: np.concatenate([more[0], out, more[1]], 1)}
    return rig.edges[e]


def bare(lid):
    """Which skin (as places gives it) is far enough from the edge to show plain skin; at the corners it takes more."""
    return lid[2] > RIM + 1.5 * np.clip((np.abs(lid[3]) - .7) / .2, 0, 1)


def places(p, i, e, box, N, on, ey):
    """Of the pixels near one eye: which show the eyeball (flat indices, rad, under, over, along, open) and which its lids' own skin
    (flat indices, lid 0 upper 1 lower, away, along, open, how much it counts)."""
    s, g = p.s, p.rig.e[e]
    r = g["r0"] * 1e3
    q = p.C2[i, slice(*BALL[e])].mean(0)
    q = s.f[i] * q[:2] / q[2] + s.pp[i]
    gx = (np.arange(N) + .5) / N * box[2] - .5
    near = np.hypot(*np.meshgrid(gx + box[0] - q[0], gx + box[1] - q[1])) * s.mm(e)[i] < 24
    out = 1 if e == "L" else -1                      # which way along the lids is away from the nose
    side = np.sign(g["B"][0, 0]) * out
    mid, hw = sum(g["span"]) / 2, (g["span"][1] - g["span"][0]) / 2
    an, nn, du, dl = p.eye_maps(i, e, box, N)
    k = np.flatnonzero(near & ey & (an < 2))
    x = (nn.reshape(-1, 3)[k] @ g["B"][0]) * g["r0"]
    du, dl = du.ravel()[k], dl.ravel()[k]
    eye = (k, an.ravel()[k] / np.arcsin(p.iris / 13), du, dl, side * (x - mid) / hw, du + dl)
    k = np.flatnonzero(near & on & ~ey)
    if not len(k):
        return eye, None
    lid, away, along, opening, b, x, h = around(p, i, e, box, N, k)
    ramp = lambda v: np.clip(v, 0, 1)
    w = ramp((REACH - away) / 4) * ramp((LIDS[-1] + .1 - np.abs(along)) / .3) * (b[:, 2] > 0)
    j = w > 0
    return eye, (k[j], lid[j], away[j], along[j], opening[j], w[j], x[j], h[j])


def around(p, i, e, box, N, k):
    """Of skin pixels k (flat indices) near an eye: lid 0 upper 1 lower, mm from its edge (negative on the rim), how far along (-1 inner,
    1 outer corner), mm between the lids there, place about the eyeball (rest head), across (m), height angle of the lid's edge as drawn.
    How far is measured on the head at rest, so that it moves with the lid."""
    s, g = p.s, p.rig.e[e]
    mid, hw = sum(g["span"]) / 2, (g["span"][1] - g["span"][0]) / 2
    side = np.sign(g["B"][0, 0]) * (1 if e == "L" else -1)
    at = p.points(i, box, N, s.X).reshape(-1, 3)[torch.tensor(k, device="cuda")]
    edges, c = lid_edges(p.rig, e), s.X[slice(*BALL[e])].mean(0)
    d, near = (v.cpu().numpy() for v in torch.stack([torch.cdist(at, cu(q)) for q in edges], 1).min(2))
    d = d * 1e3
    b = (at.cpu().numpy() - c) @ g["B"].T
    x, h = b[:, 0], np.arctan2(b[:, 1], b[:, 2])
    lid = (d[:, 0] > d[:, 1]).astype(int)
    line = (edges[0] - c) @ g["B"].T
    past = (near[:, 0] < 40) | (near[:, 0] >= len(line) - 40)       # there the lids are one line, with skin above and below it
    lid[past] = (b[:, 1] < line[near[:, 0], 1])[past]
    away = np.minimum(d[:, 0], d[:, 1])
    rim = np.where(lid == 0, h < p.rig.line(e, "U", x), h > p.rig.line(e, "L", x)) & (away < 2.5) \
        & (np.linalg.norm(b, axis=1) < g["rl"][lid] + 3e-4)
    # the pink inside the corners, and the back of the lids; not a lid that lies flatter than the ball its edge runs over
    rim |= (np.linalg.norm(b, axis=1) < g["rl"].min()) & (h < p.rig.line(e, "U", x)) & (h > p.rig.line(e, "L", x))
    away = np.where(rim, -np.minimum(away, ROLLS), away)
    U, L = (v[0] for v in p.rig.lines(e, p.lids[e][i:i + 1], x))
    return lid, away, side * (x - mid) / hw, (U - L) * g["r0"] * 1e3, b, x, np.where(lid == 0, U, L)


def at_knots(x, k):
    """Which stretch of the knots k each x falls in and how far along it; constant outside."""
    x = x.clamp(float(k[0]), float(k[-1]))
    j = (torch.searchsorted(k, x.detach().contiguous(), right=True) - 1).clamp(0, len(k) - 2)
    return j, (x - k[j]) / (k[j + 1] - k[j])


def read1(tab, x, k):
    j, t = at_knots(x, k)
    t = t[..., None]
    return tab[j] * (1 - t) + tab[j + 1] * t


@lru_cache
def curve(knots, step=.1):
    """Smooth curves through values at knots (a tuple), as straight stretches too short to see: their knots, and the matrix that gives
    the values there. A bend in the shade of smooth skin shows as a line."""
    k = np.arange(knots[0], knots[-1] + step / 2, step)
    return k, cu(CubicSpline(knots, np.eye(len(knots)), bc_type="natural")(k))


def read3(tab, a, b, c, knots=None):
    """tab (AWAY, LIDS, OPEN, 3), or of other knots, at the places a, b, c. Smooth along the first."""
    k0, k1, k2 = knots or (AWAY, LIDS, OPEN)
    k0, m = curve(tuple(k0))
    tab = torch.einsum("ij,j...->i...", m.to(tab.dtype), tab)
    out = 0
    P = [at_knots(x, cu(k)) for x, k in ((a, k0), (b, k1), (c, k2))]
    for u in (0, 1):
        for v in (0, 1):
            for w in (0, 1):
                f = 1
                for (_, t), o in zip(P, (u, v, w)):
                    f = f * (t if o else 1 - t)
                out = out + f[..., None] * tab[P[0][0] + u, P[1][0] + v, P[2][0] + w]
    return out


def banded(tab, away, along, opening, band):
    """Shade of a lid (as read3 has it) where its dark band is band (...,3) wider (log), more so outwards, and stronger (log) than usual.
    The skin above the lashes rolls in and hangs over by another amount in every shot."""
    v = read3(tab, away * torch.exp(-(band[..., 0] + band[..., 1] * along.clamp(-1, 1)).clamp(-1.5, 1.5)), along, opening)
    return v * band[..., 2:].exp()


def dark_of(d, under, over, along):
    z = d.new_zeros(1)
    n, m = len(UNDER) - 1, len(OVER) - 1
    r = d[n + m:]
    f = lambda t, x, k: read1(t[:, None], x, cu(k))[..., 0]
    return f(torch.cat([d[:n], z]), under, UNDER) + f(torch.cat([d[n:n + m], z]), over, OVER) \
        + f(torch.cat([r[:4], z, r[4:]]), along, ALONG)


class Grid:
    """Patches of photos: I (n,H,W,3) log colours at RES mm per pixel, and the pixels of them that count: pix (which, y, x), w."""

    def seen(self, shift):
        """The photos' log colours, each photo moved by shift (n,2) mm."""
        o, y, x = self.pix
        h, w = self.I.shape[1:3]
        x = (x + shift[o, 0] / self.RES).clamp(0, w - 1.001)
        y = (y + shift[o, 1] / self.RES).clamp(0, h - 1.001)
        a, b = x.detach().floor().long(), y.detach().floor().long()
        u, v = (x - a)[:, None], (y - b)[:, None]
        row = lambda b: self.I[o, b, a] * (1 - u) + self.I[o, b, a + 1] * u
        return row(b) * (1 - v) + row(b + 1) * v

    def mean(self, v):
        """Weighted mean of pixel values v over each eye."""
        add = lambda v: torch.zeros(len(self.I), device="cuda").index_add(0, self.pix[0], v)
        return add(self.w * v) / add(self.w).clamp_min(1e-6)

    def as_blurred(self, v, sig):
        """Log colours v of the pixels, blurred by sig (n,) mm in each eye, as its photo is."""
        o, y, x = self.pix
        n, (h, w) = len(self.I), self.I.shape[1:3]
        q = torch.zeros(n, h, w, 4, device="cuda")
        q[o, y, x] = torch.cat([(v.exp() - EPS).clamp_min(1e-4), torch.ones_like(v[:, :1])], 1)
        q = q.permute(0, 3, 1, 2).reshape(1, 4 * n, h, w)
        t = torch.arange(-REACHED, REACHED + 1, device="cuda") * self.RES
        k = torch.exp(-.5 * (t / sig[:, None]) ** 2)
        k = (k / k.sum(1, keepdim=True)).repeat_interleave(4, 0)[:, None]
        q = torch.nn.functional.conv2d(q, k[:, :, None], padding=(0, REACHED), groups=4 * n)
        q = torch.nn.functional.conv2d(q, k[..., None], padding=(REACHED, 0), groups=4 * n)
        q = q.reshape(n, 4, h, w)[o, :, y, x]
        return (q[:, :3] / q[:, 3:].clamp_min(1e-6) + EPS).log()


class Patches(Grid):
    """Photos of open eyes seen square on, with where every pixel's ray meets the eyeball and the ball the lids move on."""
    HALF, RES = (17., 13.), .4

    def __init__(self, p, use, c0):
        s = self.s = p.s
        self.p, self.use = p, use
        W, Hh = (int(2 * h / self.RES) for h in self.HALF)
        keys = "I w n base lit xu hu xl hl fade part".split()
        D = {k: [] for k in keys}
        self.shot = sorted({i for i, _ in use})
        for i, e in use:
            im, k = s.native(i)
            g = p.rig.e[e]
            c = p.C2[i, slice(*BALL[e])].mean(0)
            q = s.f[i] * c[:2] / c[2] + s.pp[i]
            sd = 2 * self.HALF[0] / s.mm(e)[i]
            box = (q[0] - sd / 2, q[1] - sd / 2, sd)
            cut = slice((W - Hh) // 2, (W - Hh) // 2 + Hh)
            sc = sd * k / W
            A = np.float32([[sc, 0, box[0] * k + sc / 2 - .5], [0, sc, box[1] * k + sc / 2 - .5]])
            x = im.astype(np.float32)
            x = cv2.GaussianBlur(x, (0, 0), .4 * sc) if sc > 1 else x
            x = cv2.warpAffine(x, A, (W, W), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            t, nr, on, ey = p.layers(i, box, W)
            lit = torch.zeros_like(t)
            sun = p.sun(i, im)
            lit[on] = sun[0].shade(p.points(i, box, W)[on], nr[on], sun[1])
            lit[ey] = p.on_eyes(i, lit[ey], sun)
            eye, lid = places(p, i, e, box, W, on.cpu().numpy(), ey.cpu().numpy())
            w = np.zeros(W * W)
            w[eye[0]] = 1
            w[lid[0]] = np.minimum(lid[5] * 2, 1)
            far = np.ones((2, W * W), bool)
            far[0, eye[0][ey.cpu().numpy().ravel()[eye[0]]]] = False
            far[1, lid[0][bare(lid)]] = False
            maps = []
            for f, v in zip(far, (lit, t + lit)):    # light on the eye and bare lid skin, carried on under the other
                ix = distance_transform_edt(f.reshape(W, W), return_distances=False, return_indices=True)
                maps.append(cv2.GaussianBlur(v.cpu().numpy()[ix[0], ix[1]], (0, 0), SPREAD / self.RES))
            xx, yy = np.meshgrid((np.arange(W) + .5) / W * sd - .5 + box[0], (np.arange(W) + .5) / W * sd - .5 + box[1])
            ray = np.stack([(xx - s.pp[i, 0]) / s.f[i], (yy - s.pp[i, 1]) / s.f[i], np.ones_like(xx)], 2)
            ray /= np.linalg.norm(ray, axis=2, keepdims=True)
            bq = ray @ c

            def ball(r):
                d = bq ** 2 - c @ c + r * r
                return (ray * (bq - np.sqrt(np.maximum(d, 0)))[..., None] - c) @ s.R[i], d > 0
            n, _ = ball(g["r0"])
            up, h1 = ball(g["rl"][0])
            lo, h2 = ball(g["rl"][1])
            turn = lambda v: (v @ g["B"][0], np.arctan2(v @ g["B"][1], v @ g["B"][2]))
            m = cv2.warpAffine(cv2.erode(p.mask[i].astype(np.uint8), np.ones((3, 3))), np.float32([[sd / W, 0, box[0] + .5 * sd / W - .5],
                [0, sd / W, box[1] + .5 * sd / W - .5]]), (W, W), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
            w = w.reshape(W, W) * h1 * h2
            isl = np.zeros(W * W, bool)
            isl[lid[0]] = True
            w[isl.reshape(W, W) & ~m & (cv2.dilate((~far[0]).reshape(W, W).astype(np.uint8), np.ones((9, 9))) == 0)] = 0
            v = dict(I=np.log(lin(x[..., ::-1].clip(0, 255) / 255) + EPS), w=w, n=n / g["r0"], base=maps[1], lit=maps[0])
            v["xu"], v["hu"] = turn(up)
            v["xl"], v["hl"] = turn(lo)
            # skin is where the surface is, not on the ball the lid edges run over
            # (height of its lid's edge as drawn, plus its distance from it)
            for a, new in (("xu", lid[6]), ("hu", lid[7] + lid[2] / 1e3 / g["rl"][0]), ("xl", lid[6]),
                    ("hl", lid[7] - lid[2] / 1e3 / g["rl"][1])):
                v[a].reshape(-1)[lid[0]] = new
            v["part"] = np.full((W, W), -1.)
            v["part"].reshape(-1)[lid[0]] = lid[1]
            v["fade"] = np.ones((W, W))
            v["fade"].reshape(-1)[lid[0]] = lid[5]
            for a in keys:
                D[a].append(v[a][cut])
        self.I = cu(np.stack(D["I"]))
        k = np.stack(D["w"]) > 0
        self.pix = torch.tensor(np.stack(np.nonzero(k)), device="cuda")
        for a in keys[1:]:
            setattr(self, a, cu(np.stack(D[a])[k]))
        self.blur0 = cu([np.clip(.7 * s.mm(e)[i] / s.native(i)[1], .15, 1.2) for i, e in use])     # mm: the least blur a photo has
        # small or oblique eyes say less
        self.sure = cu([min(s.native(i)[1] / s.mm(e)[i] * self.RES, 1) ** 2 * s.face(e)[i] ** 2 for i, e in use])
        self.sharp = self.contrast()
        # the lids' own lines and how the settings bend them, at points across the lid, to be read by interpolation
        self.K, self.line, self.B, self.span, self.side, self.r, self.up, self.ax0 = [], [], [], [], [], [], [], []
        for i, e in use:
            g = p.rig.e[e]
            k = np.linspace(g["span"][0] - .003, g["span"][1] + .003, 48)
            self.K.append(k)
            self.line.append([p.rig.line(e, a, k) for a in "UL"])
            self.B.append([p.rig.basis(e, a, k) for a in (0, 1)])
            self.span.append(g["span"])
            self.side.append(np.sign(g["B"][0, 0]) * (1 if e == "L" else -1))
            self.r.append([g["r0"], *g["rl"]])
            self.up.append(g["B"])
            self.ax0.append([p.apart / 2 if e == "L" else -p.apart / 2, 0])
        for a in "K line B span side r up ax0".split():
            setattr(self, a, cu(np.array(getattr(self, a))))
        self.c0 = cu(np.array([c0[e][i] for i, e in use]))
        self.iris = torch.tensor([bool(p.eyes[i, "LR".index(e)]) for i, e in use], device="cuda")
        self.g0 = cu(p.gaze[self.shot])
        self.of = torch.tensor([self.shot.index(i) for i, _ in use], device="cuda")
        self.out = cu([1. if e == "L" else -1. for _, e in use])
        self.glow = torch.zeros(len(use), 3, device="cuda")     # how much more light (log) reaches each eyeball than its socket tells
        self.band = torch.zeros(len(use), 2, 3, device="cuda")  # how both lids' dark bands differ from the usual, see banded
        self.turn = torch.zeros(len(use), 2, device="cuda")     # what each eye is turned beside the gaze of its shot

    def contrast(self):
        """How far apart each photo keeps the light and the dark of an open eye, 0..1: blur mixes iris, white and skin, and such an
        eye must not say what colour they are."""
        o, y, x = self.pix
        v = self.I[o, y, x].mean(1)
        c = []
        for k in range(len(self.use)):
            q = v[(o == k) & (self.part < 0)]
            c.append(float(q.quantile(.9) - q.quantile(.1)) if len(q) > 60 else np.nan)
        c = np.array(c)
        self.open = cu(np.isfinite(c)) > 0
        if not np.isfinite(c).any():
            return cu(np.ones(len(c)))
        c = np.clip(c / np.nanquantile(c, .9), 0, 1)
        return cu(np.nan_to_num(c, nan=np.nanmedian(c)))                  # hardly open: nothing to tell it by, so as the others are

    def lines(self, c):
        """Both lid edges of every eye as curves (n,2,K), nearly closed counting as closed, as lids.Rig.lines has it."""
        y = self.line + torch.einsum("npkb,npb->npk", self.B, c)
        u, l = y.unbind(1)
        m = (u - l).clamp(max=0) / 2
        u, l = u - m, l + m
        o = (u - l)[:, 21:27].mean(1, keepdim=True) * 13.3
        k = ((o - self.p.rig.near) / self.p.rig.ajar).clamp(0, 1)
        over = (1 - k) * .5 / 13.3
        g = u - l
        low = l + g * .3 * (1 - k)
        return torch.stack([low + g * k + over * .35, low - over * .65], 1)

    def edge(self, y, x):
        """Height of the curves y (n,K) at x, one value per pixel."""
        o = self.pix[0]
        u = ((x - self.K[o, 0]) / (self.K[o, 1] - self.K[o, 0])).clamp(0, self.K.shape[1] - 1.001)
        j = u.floor().long()
        f = u - j
        return y[o, j] * (1 - f) + y[o, j + 1] * f

    def looks(self, gz):
        """Which way every eye looks when its shot does at gz (shots,2)."""
        yaw, pit = (gz[self.of] + self.ax0 + self.turn).unbind(1)
        return torch.stack([yaw.sin() * pit.cos(), pit.sin(), yaw.cos() * pit.cos()], 1)

    def on_ball(self, c, gz):
        """Every pixel's place on the eyeball: angle from the middle of the iris (1 = its edge), mm to the upper and the lower lid."""
        o = self.pix[0]
        U, L = self.lines(c).unbind(1)
        ax = self.looks(gz)
        b = torch.einsum("mi,mki->mk", self.n, self.up[o])
        r0, h = self.r[o, 0] * 1e3, torch.atan2(b[:, 1], b[:, 2])
        x = b[:, 0] * r0 / 1e3
        return torch.acos((self.n * ax[o]).sum(1).clamp(-.9999, .9999)) / np.arcsin(self.p.iris / 13), \
            (self.edge(U, x) - h) * r0, (h - self.edge(L, x)) * r0

    def drawn(self, look, c, gz, off):
        """Log colours of every pixel that counts."""
        o = self.pix[0]
        U, L = self.lines(c).unbind(1)
        r0, ru, rl = (self.r[o] * 1e3).unbind(1)
        ax = self.looks(gz)
        an = torch.acos((self.n * ax[o]).sum(1).clamp(-.9999, .9999))
        b = torch.einsum("mi,mki->mk", self.n, self.up[o])
        mid, hw, side = self.span.mean(1)[o], (self.span[:, 1] - self.span[:, 0])[o] / 2, self.side[o]
        x0 = b[:, 0] * r0 / 1e3
        h0 = torch.atan2(b[:, 1], b[:, 2])
        eye = read1(look["rad"], an / np.arcsin(self.p.iris / 13), cu(RAD)) + self.lit \
            + dark_of(look["dark"], (self.edge(U, x0) - h0) * r0, (h0 - self.edge(L, x0)) * r0, side * (x0 - mid) / hw)[:, None] \
            + self.glow[o] + ((-side * (x0 - mid) / hw - .75) / .3).clamp(0, 1)[:, None] * cu(WET)
        wide = (U - L)[:, 21:27].mean(1)[o].detach() * ru
        uu, lu = self.edge(U, self.xu), self.edge(L, self.xu)
        du, dl = (uu - self.hu) * ru, (self.hl - self.edge(L, self.xl)) * rl
        # skin knows only its own lid; the eyeball is bounded by both
        dl, du = torch.where(self.part == 0, 20., dl), torch.where(self.part == 1, 20., du)
        gap = ((uu - lu) * ru).detach()
        A = banded(look["upper"], -du, side * (self.xu - mid) / hw, gap, self.band[o, 0])
        B = banded(look["lower"], -dl, side * (self.xl - mid) / hw, gap, self.band[o, 1])
        upper = torch.where(self.part < 0, torch.sigmoid((self.hu - (uu + lu) / 2) * ru / .3), (self.part == 0).float())[:, None]
        lid = (self.base.exp() - EPS).clamp_min(1e-4) * ((upper * A + (1 - upper) * B) * self.fade[:, None]).exp()
        a = (torch.sigmoid(du / .2) * torch.sigmoid(dl / .2) * ((self.xu - mid).abs() < hw))[:, None]
        shut = ((1.6 - wide) / .8).clamp(0, 1)[:, None]    # a slit this thin is only lashes
        eye = eye * (1 - shut) + shut * np.log(DARK)
        return torch.log((a * eye.exp() + (1 - a) * lid) * off[o, None].exp() + EPS)


def paint(p, i, e, box, N, x, sh, on, ey, look):
    """Puts eye e with its look on a drawing: x (N,N,3) linear colours without light on the eyeball, with light elsewhere, sh log light.
    In place; gives the flat indices of the pixels that show the eyeball."""
    eye, lid = places(p, i, e, box, N, on.cpu().numpy(), ey.cpu().numpy())
    look, glow, band = {k: cu(v) for k, v in look.items()}, cu(p.glow[i, "LR".index(e)]), cu(p.band[i, "LR".index(e)])
    X = x.reshape(-1, 3)
    k, rad, under, over, along, opening = eye
    if len(k):
        rad, under, over, along, opening = (cu(v) for v in (rad, under, over, along, opening))
        ix = torch.tensor(k, device="cuda")
        light, true = sh.reshape(-1, 3)[ix], ey.reshape(-1)[ix]
        if true.any() and not true.all():            # in the corners the light of the eyeball beside them
            at, m = np.stack(np.divmod(k, N), 1), true.cpu().numpy()
            j = cKDTree(at[m]).query(at[~m], k=min(30, int(m.sum())))[1].reshape(int((~m).sum()), -1)
            light = light.clone()
            light[~true] = light[true][torch.tensor(j, device="cuda")].mean(1)
        v = read1(look["rad"], rad, cu(RAD)) + dark_of(look["dark"], under, over, along)[:, None] + light + glow \
            + ((-along - .75) / .3).clamp(0, 1)[:, None] * cu(WET)
        shut = 0.
        if (along.abs() < .3).any():
            wide = opening[along.abs() < .3].median()
            shut = ((1.6 - wide) / .8).clamp(0, 1)
        X[ix] = (v * (1 - shut) + shut * np.log(DARK)).exp()
    if lid is not None and len(lid[0]):
        kk, part, away, along, opening, w = lid[:6]
        # the thin rim of a lid takes light and colour from the lid beside it, smoothly: those come from far apart at the corners
        far = bare(lid)
        if far.any() and not far.all():
            y, xx = np.divmod(kk, N)
            y0, x0 = y.min(), xx.min()
            m = np.ones((y.max() - y0 + 1, xx.max() - x0 + 1), bool)
            m[y[far] - y0, xx[far] - x0] = False
            at = distance_transform_edt(m, return_distances=False, return_indices=True)
            q = X[torch.tensor((at[0] + y0) * N + at[1] + x0, device="cuda")].log().cpu().numpy().astype(np.float32)
            q = cv2.GaussianBlur(q, (0, 0), SPREAD / (p.s.mm(e)[i] * box[2] / N))
            j, f = torch.tensor(kk[~far], device="cuda"), cu(w[~far])[:, None]
            X[j] = (X[j].log() * (1 - f) + cu(q[y[~far] - y0, xx[~far] - x0]) * f).exp().to(X.dtype)
        ix, a, b, c, w = torch.tensor(kk, device="cuda"), cu(away), cu(along), cu(opening), cu(w)
        up = torch.tensor(part == 0, device="cuda")[:, None]
        X[ix] *= (torch.where(up, *(banded(look[q], a, b, c, v) for q, v in zip(("upper", "lower"), band))) * w[:, None]).exp()
    return k


def start():
    """A look to begin with where nothing is known: dark pupil and iris, light white, bare lids."""
    shape = (len(AWAY), len(LIDS), len(OPEN), 3)
    n = len(UNDER) + len(OVER) + len(ALONG) - 3
    rad = np.log(np.interp(RAD, [.3, .5, .95, 1.05], [.01, .03, .03, .3]))[:, None].repeat(3, 1)
    return dict(rad=rad, dark=np.zeros(n), upper=np.zeros(shape), lower=np.zeros(shape), edge=np.zeros((2, 4)), axes=np.zeros(2))


def middle(v, w):
    """Weighted median of the rows of v."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    k = np.argsort(v, 0)
    c = np.cumsum(w[k], 0) / w.sum()
    return np.take_along_axis(np.take_along_axis(v, k, 0), (c < .5).sum(0)[None], 0)[0]


def own_colours(P, c, gz, shift):
    """Colours of pupil, iris and white and the size of the iris (1 = as set), read off eyes that are lined up: (rad, size), or None if too
    few show enough. Lamps mirrored in the eye only ever add light, so the iris is what its darker part shows; shade and stray skin only
    take light from the white, so that is its brighter part. Blurred eyes mix the two and hardly count."""
    o, own = P.pix[0], (P.seen(cu(shift)).exp() - EPS).clamp_min(1e-3).log() - P.lit
    rad, du, dl = P.on_ball(cu(c), cu(gz))
    deep = torch.minimum(du, dl)
    lum = own.mean(1)
    part = lambda m, a, b: own[m][(lum[m] >= lum[m].quantile(a)) & (lum[m] <= lum[m].quantile(b))].median(0)[0].cpu().numpy()
    R = []
    for k in range(len(P.use)):
        q = (o == k) & (P.part < 0)
        w, r, d = q & (rad > 1.2) & (deep > .8), q & (rad > .5) & (rad < .85) & (deep > .8), q & (rad < .3) & (deep > .5)
        if min(int(w.sum()), int(r.sum())) < 25:
            continue
        white, iris = part(w, .4, .95), part(r, 0, .5)
        a, b = iris.mean(), white.mean()
        if b - a < .5:
            continue
        # the edge: where dark turns to light, each pixel saying no more than one of the two
        m = q & (rad > .6) & (rad < 1.5) & (deep > .5)
        v = ((lum[m] - a) / (b - a)).clamp(0, 1)
        at = torch.linspace(.8, 1.25, 46, device="cuda")
        e = float(at[(torch.sigmoid((rad[m][:, None] - at) / .05) - v[:, None]).abs().mean(0).argmin()])
        R.append([float(P.sharp[k]), float(P.sure[k]), e, *(part(d, 0, .5) if d.sum() > 8 else iris), *iris, *white])
    if len(R) < 3:
        return None
    R = np.array(R)
    # blur only ever lightens an iris: the sharpest say most. For the white sharp enough is enough, as the strongest contrast of all
    # is a white with a lamp on it
    size, pupil, iris = (middle(R[:, a:b], R[:, 0] ** 4 * R[:, 1]) for a, b in ((2, 3), (3, 6), (6, 9)))
    white = middle(R[:, 9:], np.clip((R[:, 0] - .4) / .25, .02, 1) * R[:, 1])
    pupil = np.minimum(pupil, iris)                 # in a dark eye the two are alike
    t = lambda x, m, w: (1 / (1 + np.exp(-(x - m) / w)))[:, None]
    rad = pupil + (iris - pupil) * t(RAD, .38, .03) + (white - iris) * t(RAD, 1., .035)
    print(f"own colours from {len(R)} eyes; iris {float(size[0]):.2f} times the size first found")
    return rad, float(size[0])


def narrow_ones(P):
    """Which eyes the landmarks have shut or nearly so."""
    y = P.line + torch.einsum("npkb,npb->npk", P.B, P.c0)
    return (y[:, 0] - y[:, 1])[:, 21:27].mean(1) * 13.3 < type(P.p.rig).near + NARROW


def reopened(P, c, miss, narrow):
    """Settings c (n,2,4) of narrow eyes tried shut and more or less open: lids that were set out on the wrong side of shut never get
    across by small steps, as a white slit looks nothing like lashes. Another opening has to fit clearly better: a narrow
    dark eye in a blurred photo looks much like the lashes of a shut one. miss(c): misfit of each eye. Gives the settings and which
    changed."""
    g0 = (P.line[:, 0] - P.line[:, 1])[:, 21:27].mean(1)
    y = P.line + torch.einsum("npkb,npb->npk", P.B, c)
    now = (y[:, 0] - y[:, 1])[:, 21:27].mean(1) * 13.3
    at, best = c.clone(), miss(c) * .9
    changed = torch.zeros(len(c), dtype=torch.bool, device=c.device)
    for want in (-.3, 1.2, 2.4, 3.6):                # mm more than what counts as shut
        by = (now - P.p.rig.near - want) / 13.3 / g0
        for upper in (0, .5, 1.):                    # which lid does it
            q = c.clone()
            q[:, 0, 0] += upper * by
            q[:, 1, 0] += (1 - upper) * by
            m = miss(q)
            j = (m < best) & narrow
            at[j], best[j], changed[j] = q[j], m[j], True
    return at, changed


def looked_about(P, gz, turn, miss, weight, size=OWN):
    """Gaze gz (shots,2) and turns (n,2) with every shot, and then every eye, tried in directions all about: small steps stop where the
    iris is half behind a lid. miss(gz, turn): misfit of each eye, weight what it counts for."""
    step = torch.tensor([[a, b] for a in range(-4, 5) for b in range(-4, 5)], device="cuda") * np.radians(3.)
    own = lambda t: (t / size).pow(2).sum(1) * 2
    shot = lambda v: torch.zeros(len(gz), device="cuda").index_add(0, P.of, v)
    A = torch.stack([shot(weight * miss(gz + s, turn)) + ((gz + s - P.g0) / FIRST).pow(2).sum(1) * 2 for s in step])
    gz = gz + step[A.argmin(0)]
    A = torch.stack([weight * miss(gz, turn + s) + own(turn + s) for s in step])
    return gz, turn + step[A.argmin(0)]


def discs(P, c, gz, res=.15, half=13.):
    """Where the photos themselves have the iris, by a plain search: a dark disc of this person's size with a lighter ring about it,
    looked for inside the lids, foreshortened as gaze gz has it. The lids are the landmarks where those are sure, else settings c: lids
    that are half a millimetre off hide the white under an iris, and nothing holds the disc then. Gives mm to the right and down of the
    middle of the eyeball (n,2) and how clearly it shows (n,), 0 if not."""
    s, p, n = P.s, P.p, int(2 * half / res)
    ax = P.looks(cu(gz)).detach().cpu().numpy()
    yy, xx = np.mgrid[:n, :n] * res - half + res / 2

    def one(k):
        i, e = P.use[k]
        im, q = s.native(i)
        r0, mm = p.rig.e[e]["r0"] * 1e3, s.mm(e)[i]
        ray = p.C2[i, slice(*BALL[e])].mean(0)
        o = s.f[i] * ray[:2] / ray[2] + s.pp[i]
        first = lambda a: (o[a] + .5 + (-half + res / 2) / mm) * q - .5
        x = im.astype(np.float32)
        step = res / mm * q
        x = cv2.warpAffine(x, np.float32([[step, 0, first(0)], [0, step, first(1)]]), (n, n),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        L = np.log(lin(x[..., ::-1].clip(0, 255) / 255) + EPS).mean(2)
        z = np.sqrt(np.maximum(r0 ** 2 - xx ** 2 - yy ** 2, 0))
        rim = s.kp[i, np.r_[KP_UP[e], KP_LO[e]]]
        if (rim[:, 2] > .4).mean() > .8:
            hull = cv2.convexHull(((rim[:, :2] - o) * mm / res + n / 2 - .5).astype(np.float32))
            inside = cv2.fillPoly(np.zeros((n, n), np.uint8), [hull.round().astype(np.int32)], 1)
            inside = distance_transform_edt(inside) * res > .4
        else:                                        # on the ball: how far inside the lids every pixel is
            b = np.stack([xx, yy, -z], 2) @ s.R[i] @ p.rig.e[e]["B"].T
            u, l = p.rig.lines(e, np.asarray(c)[k:k + 1], b[..., 0].ravel() / 1e3)
            h = np.arctan2(b[..., 1], b[..., 2])
            inside = np.minimum(u.reshape(h.shape) - h, h - l.reshape(h.shape)) * r0 * (z > .3 * r0) > .4
        if inside.sum() * res ** 2 < 40:
            return 0, 0, 0
        X, Y, L = xx[inside], yy[inside], L[inside]
        light = np.quantile(L, .9)
        L, spread = np.minimum(L, light), light - np.quantile(L, .15)
        ray, w = ray / np.linalg.norm(ray), s.R[i] @ ax[k]
        w = np.r_[(w - w @ ray * ray)[:2], w @ ray]
        d, rad, flat = w[:2] / (np.linalg.norm(w[:2]) + 1e-9), p.iris / 13 * r0, max(abs(w[2]), .5)

        def clear(x, y):
            r = np.hypot(((X - x) * d[0] + (Y - y) * d[1]) / flat, (Y - y) * d[0] - (X - x) * d[1]) / rad
            on, rim, out = r < 1, (r > .72) & (r < .97), (r > 1.06) & (r < 1.32)
            if on.sum() * res ** 2 < .4 * np.pi * rad ** 2 * flat or min(rim.sum(), out.sum()) * res ** 2 < 1:
                return -9.
            return (L[out].mean() - L[rim].mean() - .5 * L[on].std()) / max(spread, .1)
        steps = lambda x, r, by: np.arange(x - r, x + r + 1e-6, by)
        grid = lambda x, y, r, by: max((clear(a, b), a, b) for a in steps(x, r, by) for b in steps(y, r, by))
        v, x, y = grid(0, 0, 9, .6)
        v, x, y = grid(x, y, .6, .15)
        return x, y, float(np.clip((v - CLEAR[0]) / (CLEAR[1] - CLEAR[0]), 0, 1) * np.clip((spread - .5) / .4, 0, 1))
    with ThreadPoolExecutor(6) as ex:
        r = np.array(list(ex.map(one, range(len(P.use)))))
    return r[:, :2], r[:, 2]


def settled(P, c, gz, shift):
    """Where line_up has to start with photos that stay where they are: lids c and gaze gz as found while each was moved by shift (n,2) mm,
    every iris moved along with its photo instead."""
    ax = P.looks(cu(gz))
    R = cu(np.stack([P.s.R[i] for i, _ in P.use]))
    by = torch.einsum("nij,ni->nj", R, torch.nn.functional.pad(cu(shift), (0, 1))) / (P.r[:, :1] * 1e3)
    new = torch.nn.functional.normalize(ax + by - ax * (ax * by).sum(1, keepdim=True), dim=1)
    angles = lambda v: torch.stack([torch.atan2(v[:, 0], v[:, 2]), v[:, 1].clamp(-1, 1).asin()], 1)
    return cu(c), cu(gz), P.turn + angles(new) - angles(ax)


def line_up(P, look, free=True, steps=250, eff=400., say="", known=None, still=None):
    """Turns each eye, shifts its lids and its photo until the patches P show the look best; free: the look is found along with it, save
    for the colours of the eyeball where they are given (known).
    Landmarks may follow the lashes or the outer rim of a lid instead of the edge of what one sees of the eye, and always in the same way:
    how far off they are is part of the look (edge, settings of both lids), found from all eyes together. So is how far each eye's own axis
    is from where the other looks (axes, half of it, yaw and pitch): eyeballs are never quite where the head model has them, a millimetre is
    five degrees. Beside that every eye may be turned a little, left in P.turn.
    A photo moved to fit says that the head is not quite where it was thought to be. It helps to learn the look, but eyes and lids are to be
    drawn where the photo has them: still (lids, gaze, turns, see settled) starts from those and leaves all photos in place.
    Gives the look, lid settings (n,2,4), gaze (shots,2), shifts of the photos (n,2) mm, misfit (n)."""
    # few or small eyes must still be heard over what is assumed: the best ones count in full
    weight = P.sure * P.sharp ** (2 if free else 1)
    best = (weight[P.open] if P.open.any() else weight).sort(descending=True)[0][:BEST].mean()
    weight = (weight / best).clamp(max=1)
    look = {**look, "axes": look.get("axes", np.zeros(2))}
    look = {k: cu(look[k]).clone().requires_grad_(free and (k != "rad" or known is None))
        for k in ("rad", "dark", "upper", "lower", "edge", "axes")}
    if known is not None:
        look["rad"] = cu(known)
    c, gz = P.c0.clone().requires_grad_(), P.g0.clone().requires_grad_()
    off, shift = torch.zeros(len(P.use), device="cuda", requires_grad=True), torch.zeros(len(P.use), 2, device="cuda", requires_grad=True)
    # blur makes a white smaller and duller; the drawing must have the photo's, or lids close to make up for it
    soften = torch.zeros(len(P.use), device="cuda", requires_grad=True)
    turn = torch.zeros(len(P.use), 2, device="cuda", requires_grad=True)
    own = OWN
    if still is not None:
        flip = torch.stack([torch.ones_like(P.side), P.side] * 2, 1)[:, None]
        for v, new in ((c, still[0] - look["edge"] * flip), (gz, still[1]), (turn, still[2] - P.out[:, None] * look["axes"])):
            v.data.copy_(new)
        own = PLACE
        look["axes"].requires_grad_(False)          # each eye is found by itself now
        spot, plain = (cu(v) for v in discs(P, still[0].cpu().numpy(), still[1].cpu().numpy()))
        # the iris is nearer than the middle of the eyeball, which moves it in the photo of a face that is not straight ahead
        ray = np.stack([P.p.C2[i, slice(*BALL[e])].mean(0) for i, e in P.use])
        turned = np.stack([P.s.R[i] for i, _ in P.use])
        turned = cu(turned[:, :2] - (ray[:, :2] / ray[:, 2:])[:, :, None] * turned[:, 2:])
        far = (P.r[:, 0] * 1e3) ** 2 - (P.p.iris / 13 * P.r[:, 0] * 1e3) ** 2
    RATE = (.015, .01, .03, .08 * (still is None), .03, .005) + ((.04, .01, .005) if free else ())
    learned = [[v for k, v in look.items() if v.requires_grad and k not in ("edge", "axes")], [look["edge"]],
        [look["axes"]] if look["axes"].requires_grad else []] if free else []
    flip = torch.stack([torch.ones_like(P.side), P.side] * 2, 1)[:, None]        # tilt and twist are mirrored in the other eye
    P.glow = torch.zeros(len(P.use), 3, device="cuda", requires_grad=still is not None)
    P.band = torch.zeros(len(P.use), 2, 3, device="cuda", requires_grad=still is not None)
    if still is not None:
        learned, RATE = learned + [[P.glow], [P.band]], RATE + (.03, .03)
    opt = torch.optim.Adam([dict(params=q, lr=0) for q in [[c], [gz], [off], [shift], [soften], [turn]] + learned])
    r = P.r[:, 1:, None] * 1e3
    d2 = lambda t, a: t.diff(dim=a).diff(dim=a).pow(2).sum()
    first, narrow = None, narrow_ones(P)
    for it in range(steps):
        for q, lr in zip(opt.param_groups, RATE):
            q["lr"] = lr * min(1, 2 * (1 - it / steps))
        # with the colours known, white where the photo is dark is a lid out of place or shade: at first the pull grows with the
        # difference, and while shade is learned it stays that way
        soft = .3 if known is None and free else max(.8 if free else .3, WIDE * (1 - 1.6 * it / steps))
        at = c + look["edge"] * flip
        P.turn = P.out[:, None] * look["axes"] + turn
        blur = (P.blur0 * soften.exp()).clamp(.1, 2.5)
        P.p.rig.allow(look["edge"].detach().cpu().numpy())
        if it == steps // 2:
            with torch.no_grad():
                miss = lambda q: P.mean(torch.log1p(((P.as_blurred(P.drawn(look, q, gz, off), blur)
                    - P.seen(shift)) / soft).pow(2)).mean(1))
                q, moved = reopened(P, at, miss, narrow)
                c += q - at
                if moved.any():
                    print(f"{say}{int(moved.sum())} narrow eyes opened or shut anew")
            at = c + look["edge"] * flip
        if it in (steps // 4, steps // 2 + 1):
            def off_by(g, t):
                P.turn = P.out[:, None] * look["axes"] + t
                return P.mean(torch.log1p(((P.as_blurred(P.drawn(look, at, g, off), blur) - P.seen(shift)) / soft).pow(2)).mean(1))
            with torch.no_grad():
                g, t = looked_about(P, gz, turn, off_by, eff * weight, own)
                gz += g - gz
                turn += t - turn
            P.turn = P.out[:, None] * look["axes"] + turn
        data = P.mean(torch.log1p(((P.as_blurred(P.drawn(look, at, gz, off), blur) - P.seen(shift)) / soft).pow(2)).mean(1))
        # an eye that fits badly is doubted, but a sharp one has more to miss than a blurred one
        bad = data.detach() / P.sharp.clamp_min(.3)
        trust = weight / (1 + (bad / bad.median() / 1.5) ** 4)
        # the landmarks are good to about half a millimetre, the first gaze to some 8 degrees, the head's place to about 1.5 mm
        bend, alike = (torch.einsum("npkb,npb->npk", P.B, v) * r for v in (c - P.c0, at - c))
        bend2 = (bend / (LAND if still is None else HOLD)).pow(2).mean(2)
        # an open eye is where landmarks say; whether a narrow one is shut they often get wrong
        prior = (torch.where(narrow[:, None], torch.log1p(bend2), bend2) + (alike / ALIKE).pow(2).mean(2)).sum() * 2 \
            + ((gz - P.g0) / FIRST).pow(2).sum() * 2 + (off / .3).pow(2).sum() + (shift / 1.5).pow(2).sum() * 2 \
            + ((soften - .4) / .6).pow(2).sum() + (turn / own).pow(2).sum() * 2 + (look["axes"] / AXES).pow(2).sum() * 2
        reg = 0
        if still is not None:                        # the iris is where the photo plainly has it
            at_ = torch.einsum("nij,nj->ni", turned, P.looks(gz)) * far.sqrt()[:, None]
            reg = (plain * torch.log1p(((at_ - spot) / SPOT).pow(2).sum(1))).sum() * 20
            tint = P.glow - P.glow.mean(1, keepdim=True)
            reg = reg + (P.glow.mean(1) / GLOW).pow(2).sum() + (tint / TINT).pow(2).sum() + (P.band / cu(BAND)).pow(2).sum()
        if free:
            # smooth, hardly tinted, hardly lighter than bare skin, alike where the lids meet; a black pupil, an even iris and white
            reg = reg + 2 * (torch.einsum("npkb,npb->npk", P.B, at - c) * r / 1.5).pow(2).mean()
            for v in (look["upper"], look["lower"]):
                reg = reg + .3 * (.2 * d2(v, 0) + d2(v, 1) + .5 * d2(v, 2) + .3 * v.pow(2).sum()
                    + 60 * (v - v.mean(-1, keepdim=True)).pow(2).sum() + 4 * (v - .1).clamp_min(0).pow(2).sum())
            rad = look["rad"]
            reg = reg + 5 * (look["upper"] - look["lower"])[:2, [0, 1, 2, -3, -2, -1]].pow(2).sum() + 4 * look["dark"].pow(2).sum() \
                + (rad[:2] - np.log(.008)).pow(2).sum() + 5 * (rad[[0, 3, 7, 8]] - rad[[1, 4, 8, 9]]).pow(2).sum()
        loss = eff * (trust * data).sum() + prior + reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = data.detach() if first is None else first
    P.turn, P.glow, P.band = P.turn.detach(), P.glow.detach(), P.band.detach()
    with torch.no_grad():
        m = lambda v: float(v.median())
        alike = (torch.einsum("npkb,npb->npk", P.B, at - c) * r)[:, :, 16:32].mean((0, 2))
        print(f"{say}{len(P.use)} eyes lined up: misfit {m(first):.3f} -> {m(data):.3f}; lids moved {float(bend.abs().mean()):.2f} mm, "
            f"of all alike {float(alike[0]):+.2f} upper {float(alike[1]):+.2f} lower, "
            f"gaze {np.degrees(m((gz - P.g0).norm(dim=1))):.1f} degrees, left eye against right "
            f"{2 * np.degrees(float(look['axes'][0])):+.1f} out {2 * np.degrees(float(look['axes'][1])):+.1f} up, "
            f"photos {m(shift.norm(dim=1)):.2f} mm, blurred {m(blur):.2f} mm")
    out = lambda v: v.detach().cpu().numpy().astype(float)
    return {k: out(v) for k, v in look.items()}, out(c + look["edge"] * flip), out(gz), out(shift), out(data)
