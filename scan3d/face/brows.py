"""Eyebrows that go up, down and together as in each shot. The solve leaves them where the average face has them, up to 5 mm off when
somebody frowns. The skin about the eyes is laid out flat for every shot, all shots are lined up on one shared picture that gets
sharper as they do, and what each had to be moved by is how its brows moved. Needs dark brows no more than any other marking there.

Also here: poses the network got plainly wrong, put right from landmarks on parts of the head that do not move."""
import cv2
import numpy as np
import nvdiffrast.torch as dr
import torch
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..facefit import normals
from . import fine
from .common import BALL, CURVE, EPS, F0, State, cu, gl, lin

STEP = .5                                            # mm per pixel of the flat picture of the eye region, seen from the front
XS, YS = np.arange(-66, 66.1, STEP), np.arange(36, -8.1, -STEP)
USUAL = np.array([4., 2., 1.5, .7, 1.5, 1.])         # mm that brows usually go: up (all, tilt, arch, S), outwards (all, stretch)
BROW = np.arange(79, 96)                             # landmarks of both
SURE = .6                                            # likeness to the shared picture below which nothing was found
MARKS, STRAY = .5, 1.5                               # what landmarks count beside likeness, and mm that they stray
CLEAR = .81, .93                                     # likeness found without them up to which they count fully, and from which hardly
WRONG = 6.                                           # mm that landmarks are off in a pose that is a mistake, not just imprecise


def between_eyes(X):
    return (X[slice(*BALL["L"])].mean(0) + X[slice(*BALL["R"])].mean(0)) / 2


def ramp(x, a, b):
    t = ((x - a) / (b - a)).clip(0, 1)
    return t * t * (3 - 2 * t)


def moved(c, side, x, y):
    """How far (mm, to the left of the head and up) skin at x, y (mm from between the eyes) goes for brow settings c (6 numbers, or 6
    arrays that go with x) of one side (1 the head's left, -1 its right). Fades out to the lids, the hairline and the temples."""
    u = ((x * side - 31) / 22).clip(-1.3, 1.3)
    w = ramp(y, 2, 11) * (1 - ramp(y, 26, 50)) * (1 - ramp(x * side, 56, 72))
    return (c[4] + c[5] * u) * side * w, (c[0] + c[1] * u + c[2] * (u * u - .4) + c[3] * (u ** 3 - .6 * u)) * w


def move(X, P, a):
    """Posed heads P (N,V,3) of the resting head X with their brows moved along the skin: a {side: (N,6)}."""
    q = (X - between_eyes(X)) * 1e3
    k = np.flatnonzero((q[:, 2] > -45) & (np.abs(q[:, 0]) < 72) & (q[:, 1] > 2) & (q[:, 1] < 50) & (np.arange(len(X)) < 3931))
    x, y = q[k, 0], q[k, 1]
    n = normals(torch.tensor(P), torch.tensor(F0)).numpy()[:, k]
    P, both = P.copy(), ramp(x, -8, 8)
    for i in range(len(P)):
        d = np.zeros((len(k), 3))
        for e, side, w in (("L", 1, both), ("R", -1, 1 - both)):
            dx, dy = moved(a[e][i], side, x, y)
            d[:, 0] += dx * w
            d[:, 1] += dy * w
        d[:, 2] = -(n[i, :, 0] * d[:, 0] + n[i, :, 1] * d[:, 1]) / n[i, :, 2].clip(.35)
        P[i, k] += d * ramp(q[k, 2], -45, -30)[:, None] * 1e-3
    return P


def blur(v, mm):
    r = int(3 * mm / STEP) + 1
    k = torch.exp(-.5 * (torch.arange(-r, r + 1, device=v.device) * STEP / mm) ** 2)
    k = k / k.sum()
    v = torch.nn.functional.conv2d(torch.nn.functional.pad(v[:, None], (r, r, 0, 0), mode="replicate"), k[None, None, None])
    return torch.nn.functional.conv2d(torch.nn.functional.pad(v, (0, 0, r, r), mode="replicate"), k[None, None, :, None])[:, 0]


def smooth(v, m, mm):
    return blur(v * m, mm) / blur(m, mm).clamp_min(1e-3)


def flat(p):
    """The skin about the eyes of every shot of painter p, laid flat: brightness (log, only what is finer than a cm), and how well it
    is seen (N,H,W)."""
    s, sample = p.s, torch.nn.functional.grid_sample
    F = p.fc[~p.isey].contiguous()
    q = fine.points(cu((s.X - between_eyes(s.X)) * 1e3))
    H, W = len(YS), len(XS)
    u = torch.stack([(q[:, 0] - XS[0] + STEP / 2) / (W * STEP) * 2 - 1, (YS[0] + STEP / 2 - q[:, 1]) / (H * STEP) * 2 - 1,
        -q[:, 2] / 300, torch.ones(len(q), device="cuda")], 1)
    r, _ = dr.rasterize(gl(), u[None].contiguous(), F, (H, W))
    v = F[(r[0, ..., 3] - 1).long().clamp_min(0)].long()
    b = torch.stack([r[0, ..., 0], r[0, ..., 1], 1 - r[0, ..., 0] - r[0, ..., 1]], 2)[..., None]
    at = lambda V: (V[v] * b).sum(2)
    I, M = [], []
    for i in range(s.N):
        im, k = s.native(i)
        Y, C, n = (at(v) for v in p.finer(i))
        n = torch.nn.functional.normalize(n, dim=2) @ cu(s.R[i]).T
        face = -(n * torch.nn.functional.normalize(C, dim=2)).sum(2)
        g = ((float(s.f[i]) * C[..., :2] / C[..., 2:] + cu(s.pp[i])) + .5) / 512 * 2 - 1
        read = lambda t: sample(t[None], g[None], align_corners=False)[0].permute(1, 2, 0)
        front = (read(p.points(i, (0, 0, 512), 512).permute(2, 0, 1)) - Y).norm(dim=2) < .006
        L = np.log(lin(im[..., ::-1] / 255.) + EPS).astype(np.float32).mean(2)
        L = cv2.GaussianBlur(L, (0, 0), max(.6 * k / s.mm("L")[i], .3))
        y = read(cu(L)[None])[..., 0]
        there = (g.abs() < .98).all(2) & (read(cu(im.max(2) > 0)[None])[..., 0] > .9) & (y > -4.6) & (y < 1.5)
        I.append(y)
        M.append((face.clamp(0, 1) * (face > .3) * front * there * (r[0, ..., 3] > 0)).float())
    I, M = torch.stack(I), torch.stack(M)
    return (I - smooth(I, M, 9.)).clamp(-1.2, .8), M


class Side:
    """Lines up one side's brow."""

    def __init__(self, side):
        self.side = side
        self.X, self.Y = torch.meshgrid(cu(XS), cu(YS), indexing="xy")
        x, y = self.X * side, self.Y
        self.win = torch.exp(-.5 * (((x - 31).abs() / 24).clamp_min(.6) - .6) ** 2 / .09) * torch.sigmoid(y - 5) * torch.sigmoid(
            (27 - y) / 1.5)

    def seen(self, M, least=.3):
        return (M * self.win).sum((1, 2)) / self.win.sum() > least

    def warp(self, v, a):
        """Pictures v with brows a (N,6) put back to rest."""
        dx, dy = moved(a.T[:, :, None, None], self.side, self.X, self.Y)
        g = torch.stack([(self.X + dx - XS[0] + STEP / 2) / (len(XS) * STEP) * 2 - 1,
            (YS[0] + STEP / 2 - self.Y - dy) / (len(YS) * STEP) * 2 - 1], 3)
        return torch.nn.functional.grid_sample(v[:, None], g, align_corners=False)[:, 0]

    def like(self, v, M, T, a):
        v, w = self.warp(v, a), self.warp(M, a) * self.win
        n = w.sum((1, 2)).clamp_min(1e-3)
        c = lambda p: (p * w).sum((1, 2)) / n
        v, t = v - c(v)[:, None, None], T - c(T.expand_as(v))[:, None, None]
        return c(v * t) / (c(v * v) * c(t * t)).clamp_min(1e-6).sqrt()

    def off(self, a, marks):
        """How far off, on average (log), brows a leave the landmarks: marks (at (k,2), moved by (N,k,2), weight (N,k))."""
        at, by, w = marks
        dx, dy = moved(a.T[:, :, None], self.side, at[:, 0], at[:, 1])
        d = ((torch.stack([dx, dy], 2) - by) / STRAY).pow(2).sum(2)
        return (torch.log1p(d) * w).sum(1) / at.shape[0]

    def find(self, f, M, T, a, mm, jumps=(0.,), steps=40, marks=None):
        """Settings a (N,6) that make pictures f most like T, both blurred by mm, tried from each jump up or down; and the likeness.
        Where a brow is a smear, the shadow under it looks more like one: landmarks hold it."""
        fb, Tb, sd = smooth(f, M, mm), smooth(T[None], torch.ones_like(T)[None], mm), cu(USUAL)
        best = None
        for z in jumps:
            x = a.clone()
            x[:, 0] += z
            x.requires_grad_(True)
            o = torch.optim.Adam([x], lr=.3)
            cost = lambda r: 1 - r + .02 * ((x / sd) ** 2).sum(1) + (0 if marks is None else MARKS * self.off(x, marks))
            for _ in range(steps):
                o.zero_grad()
                cost(self.like(fb, M, Tb, x)).sum().backward()
                o.step()
            with torch.no_grad():
                r = self.like(fb, M, Tb, x)
                new = torch.cat([cost(r)[:, None], r[:, None], x], 1).detach()
            best = new if best is None else torch.where((new[:, 0] < best[:, 0])[:, None], new, best)
        return best[:, 2:], best[:, 1]

    def doubted(self, r, marks):
        """The landmarks marks, counting less for shots whose brow is found clearly: likeness r (N,)."""
        return marks and (*marks[:2], marks[2] * ((CLEAR[1] - r) / (CLEAR[1] - CLEAR[0])).clamp(.05, 1)[:, None])

    def share(self, f, M, marks=None):
        """The shared picture of all shots, and how each has its brow."""
        T = (f * M).sum(0) / M.sum(0).clamp_min(1e-3)
        a, m0 = torch.zeros(len(f), 6, device="cuda"), marks
        for k, mm in enumerate((2.5, 2., 1.5, 1.2, 1., .8)):
            a, r = self.find(f, M, T, a, mm, (0., -5., -2.5, 2.5) if k < 3 else (0.,), marks=m0)
            m0 = self.doubted(self.find(f, M, T, a, mm)[1], marks)
            w = r.clamp_min(0) ** 2
            a = a - (a * w[:, None]).sum(0) / w.sum().clamp_min(1e-6)            # at rest is where they usually are
            v, m = self.warp(f, a), self.warp(M, a) * w[:, None, None]
            T = (v * m).sum(0) / m.sum(0).clamp_min(1e-3)
            for _ in range(3):
                q = m / (1 + ((v - T) / .2) ** 2)
                T = (v * q).sum(0) / q.sum(0).clamp_min(1e-3)
        return T, *self.find(f, M, T, a, .8, marks=m0)

    def pose(self, f, M, T, marks=None):
        for m in (None, marks) if marks else (None,):
            a = torch.zeros(len(f), 6, device="cuda")
            m = m and self.doubted(r, m)
            for mm, jumps in ((2.5, (0., -5., -2.5, 2.5)), (1.5, (0., -2.5, 2.5)), (.8, (0.,))):
                a, r = self.find(f, M, T, a, mm, jumps, marks=m)
        return a, r


def file(s):
    return s.H / f"brows_{s.tag}.npz"


def forget(s):
    file(s).unlink(missing_ok=True)


def of(s):
    """Brow settings saved for these shots, or None."""
    f = file(s)
    if not f.exists():
        return None
    z = np.load(f)
    return {e: z[e] for e in "LR"} if np.array_equal(z["names"].astype(str), s.names) else None


def fit_brows(sub):
    """brows_fit.npz and brows_held.npz: how the brows are in every shot. The shared picture comes from the fitted shots only."""
    from .paint import Painter
    T, slope = {}, 1.
    for tag in ("fit", "held"):
        forget(State(sub, tag))
        p = Painter(sub, tag)
        f, M = flat(p)
        at, A = places(p, True) if not T else (at, landed(p))
        usual = np.nanmedian(A, 0) if not T else usual
        mid = between_eyes(p.s.X)
        a, r = {e: np.zeros((p.s.N, 6)) for e in "LR"}, {e: np.zeros(p.s.N) for e in "LR"}
        for e, side in (("L", 1), ("R", -1)):
            S = Side(side)
            k = S.seen(M)
            j = np.array([j for j in BROW if (at[j, 0] - mid[0]) * side > 0], int)       # not so if never seen
            d = (A[:, j] - usual[j]) * 1e3
            w = np.isfinite(d[..., 0]) * (np.linalg.norm(np.nan_to_num(d), axis=2) < 12) / (1 + (p.s.noise[:, j] * p.s.mm(e)[:, None]) ** 2)
            marks = lambda k: None if len(j) < 4 else (cu((at[j, :2] - mid[:2]) * 1e3), cu(np.nan_to_num(d[..., :2]))[k], cu(w)[k])
            if k.sum() < 6 and e not in T or not k.any():
                continue
            if e not in T:
                T[e], b, q = S.share(f[k], M[k], marks(k))
            else:
                b, q = S.pose(f[k], M[k], T[e], marks(k))
            k = k.cpu().numpy()
            a[e][k], r[e][k] = b.cpu().numpy(), q.cpu().numpy()
        ok = {e: r[e] > SURE for e in "LR"}
        both = ok["L"] & ok["R"]
        if tag == "fit" and both.sum() > 8:          # how much the two go up together
            x, y = a["L"][both, 0], a["R"][both, 0]
            slope = float(np.clip((x * y).sum() / max((x * x).sum(), (y * y).sum(), 1e-6), 0, 1))
        for e in "LR":
            a[e][~ok[e]] = 0
        for e, o in ("LR", "RL"):
            k = ~ok[e] & ok[o]
            a[e][k, 0] = a[o][k, 0] * slope
        np.savez(file(p.s), names=p.s.names, L=a["L"], R=a["R"], likeL=r["L"], likeR=r["R"], together=slope,
            **{"flat" + e: t.cpu().numpy() for e, t in T.items()})
        v = np.concatenate([a[e][ok[e], 0] for e in "LR"])
        if len(v):
            print(f"{tag}: brows read {len(v)} times in {p.s.N} shots, {np.quantile(v, .05):+.1f} to {np.quantile(v, .95):+.1f} mm from"
                f" where they usually are")


def landed(p):
    """Where on the resting head each landmark falls in every shot of painter p (N,n,3), nan if beside it."""
    s, n = p.s, p.s.kp.shape[1]
    A = np.full((s.N, n, 3), np.nan)
    for i in range(s.N):
        V = p.points(i, (0, 0, 512), 512, V=s.X).cpu().numpy()
        q = np.nan_to_num(s.kp[i, :, :2], nan=-1).round().astype(int)
        ok = (q > 1).all(1) & (q < 510).all(1) & (s.kp[i, :, 2] > .4)
        a = V[q[:, 1].clip(0, 511), q[:, 0].clip(0, 511)]
        ok &= np.abs(a).sum(1) > 0
        A[i, ok] = a[ok]
    return A


def places(p, all=False):
    """Where each landmark sits on the resting head (n,3), nan if never seen, from the shots of painter p; all: and what landed gives."""
    s, n, A = p.s, p.s.kp.shape[1], landed(p)
    N = np.stack([v.cpu().numpy() for v in p.nr])
    faces = -(np.einsum("nij,nvj->nvi", s.R, N) * s.C).sum(2) / np.linalg.norm(s.C, axis=2)
    out, tree = np.full((n, 3), np.nan), cKDTree(s.X[:3931])
    for k in np.flatnonzero(np.isfinite(A[..., 0]).sum(0) >= 8):
        use = np.isfinite(A[:, k, 0])
        for _ in range(4):                           # only where it is in sight: hidden ones land on what is in front
            a = A[use, k]
            m = np.median(a, 0)
            for _ in range(10):                      # where most of them agree
                w = 1 / (np.linalg.norm(a - m, axis=1) + 1e-3)
                m = (a * w[:, None]).sum(0) / w.sum()
            see = np.isfinite(A[:, k, 0]) & (faces[:, tree.query(m)[1]] > .5)
            if see.sum() < 6:
                break
            use = see
        out[k] = m
    return (out, A) if all else out


def still(X, at):
    """Which landmarks sit on parts that no expression moves: nose, corners of the eyes, ears."""
    q = (at - between_eyes(X)) * 1e3
    corner = np.array([X[CURVE[e][k][j]] for e in "LR" for k in (0, 1) for j in (0, -1)])
    near = np.linalg.norm(at[:, None] - corner[None], axis=2).min(1) * 1e3
    nose = (np.abs(q[:, 0]) < 22) & (q[:, 1] < 6) & (q[:, 1] > -42) & (q[:, 2] > 18)
    return np.isfinite(q[:, 0]) & (nose | (near < 3) | ((q[:, 2] < -60) & (q[:, 1] > -60) & (np.abs(q[:, 0]) > 50)))


def right_poses(sub):
    """Puts right the poses in eyestate_*.npz whose landmarks are far off, if another pose explains most of them. The rest are better as
    they are: the network sees the whole face."""
    from .paint import Painter
    at = None
    for tag in ("fit", "held"):
        p = Painter(sub, tag, lids=False)
        s = p.s
        if at is None:
            at = places(p)
            use = np.flatnonzero(still(s.X, at))
            v = cKDTree(s.X[:3931]).query(np.nan_to_num(at))[1]
            off = at - s.X[v]
        if len(use) < 12:
            return
        forget(s)
        z = dict(np.load(s.H / f"eyestate_{tag}.npz"))
        for i in range(s.N):
            Y, sg = s.P[i][v[use]] + off[use], np.hypot(s.noise[i, use] * s.mm("L")[i], 2.)
            n = p.nr[i].cpu().numpy()[v[use]] @ s.R[i].T
            c = Y @ s.R[i].T + s.t[i]
            g = (-(n * c).sum(1) / np.linalg.norm(n, axis=1) / np.linalg.norm(c, axis=1) > .35) & (s.kp[i, use, 2] > .5)
            if g.sum() < 12:
                continue
            Y, sg, k, mm = Y[g], sg[g], s.kp[i, use[g], :2], s.mm("L")[i]
            c0 = Y.mean(0)

            def pose(x):
                R = Rotation.from_rotvec(x[:3]).as_matrix() @ s.R[i]
                return R, (s.R[i] @ c0 + s.t[i]) * np.exp(x[5]) + np.r_[x[3:5] * 1e-3, 0] - R @ c0

            def miss(x):
                R, t = pose(x)
                C = Y @ R.T + t
                return (s.f[i] * C[:, :2] / C[:, 2:] + s.pp[i] - k) * mm

            def cost(x):
                r = miss(x) / sg[:, None]
                return np.r_[(r / np.sqrt(1 + (r ** 2).sum(1, keepdims=True) / 4)).ravel(), x[:3] / .07, x[3:5] / 3, x[5] / .04]
            typical = lambda x: np.median(np.linalg.norm(miss(x), axis=1))
            before = typical(np.zeros(6))
            if before < WRONG:
                continue
            x = least_squares(cost, np.zeros(6)).x
            if typical(x) < before / 2:
                z["R"][i], z["t"][i] = pose(x)
                print(f"{tag} {s.names[i]}: pose was {before:.1f} mm off, now {typical(x):.1f}")
        np.savez(s.H / f"eyestate_{tag}.npz", **z)
