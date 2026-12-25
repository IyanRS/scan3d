"""What every part of the face code shares: the head model's points, the posed head of every shot, light and colour."""
import functools
from pathlib import Path

import cv2
import numpy as np
import torch

MP = str(Path(__file__).resolve().parents[2] / "models" / "flame" / "facefit_flame.npz")
WORK = ("head", "rdf", "held")                       # inside the subject's folder: everything read and written here
EPS = .004                                           # colours are worked on as log(linear light + EPS)
SKIN_END = 3931                                      # vertices before this are skin, after it the eyeballs
BALL = {"L": (3931, 4477), "R": (4477, 5023)}
# Sapiens' 308 landmarks: lid edges and irises of the person's left and right eye
KP_UP = {"L": np.arange(96, 113), "R": np.arange(120, 137)}
KP_BROW = {"L": [88, 94, 91, 95, 89], "R": [79, 86, 82, 85, 80]}            # lower edge of the eyebrows, from the nose out
KP_LO = {"L": np.arange(144, 161), "R": np.arange(161, 178)}
IRIS = {"L": 272, "R": 281}
# Sapiens' body-part labels
LOWER_LIP, UPPER_LIP, LOWER_TEETH, UPPER_TEETH, TONGUE = 24, 25, 26, 27, 28

_m = np.load(MP)
V0 = _m["template"].astype(float)
F0 = _m["faces"].astype(int)
SKIN = _m["use"].astype(bool)

cu = T32 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda")
T64 = lambda x: torch.tensor(np.asarray(x), dtype=torch.float64, device="cuda")


def lin(x):
    """sRGB 0..1 to linear light."""
    return np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)


def enc(x):
    """Linear light to sRGB 0..1."""
    return np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055)


@functools.lru_cache(None)
def gl():
    import nvdiffrast.torch as dr
    return dr.RasterizeCudaContext()


def mouth_loop():
    """The open edge behind the lips, as a ring of points (the head model has no inside of the mouth)."""
    F = F0[(F0 < SKIN_END).all(1)]
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    have = set(map(tuple, E.tolist()))
    nxt = {a: b for a, b in have if (b, a) not in have}
    loops = []
    while nxt:
        a, b = nxt.popitem()
        r = [a]
        while b != a:
            r.append(b)
            b = nxt.pop(b)
        loops.append(r)
    mid = (V0[BALL["L"][0]:BALL["L"][1]].mean(0) + V0[BALL["R"][0]:BALL["R"][1]].mean(0)) / 2 - [0, .065, 0]
    r = min(loops, key=lambda r: np.linalg.norm(V0[r].mean(0) - mid))
    k = r.index(min(r))
    return np.array(r[k:] + r[:k])


LOOP = mouth_loop()


def lid_curves():
    """Upper and lower lid edge of each eye as chains of vertices, inner corner side first by x: the outer, front-facing rim of
    the lid margin."""
    out = {}
    e1, e2 = V0[F0[:, 1]] - V0[F0[:, 0]], V0[F0[:, 2]] - V0[F0[:, 0]]
    n = np.zeros_like(V0)
    for i in range(3):
        np.add.at(n, F0[:, i], np.cross(e1, e2))
    nz = n[:, 2] / (np.linalg.norm(n, axis=1) + 1e-20)
    for e, (a, z) in BALL.items():
        c = V0[a:z].mean(0)
        q = V0 - c
        g = np.linalg.norm(q, axis=1) - .013
        sg = 1 if c[0] > 0 else -1
        x, y = q[:, 0] * sg * 1e3, q[:, 1] * 1e3
        mid = -.6
        near = np.flatnonzero(SKIN & (np.abs(x) < 12) & (np.abs(y) < 8) & (q[:, 2] > .002) & (nz > .3) & (g > 2e-4)
            & (g < 1.6e-3))
        row = []
        for m in (y[near] > mid, y[near] < mid):
            k = near[m]
            lst = []
            for x0 in np.arange(-9, 11.1, 1.0):
                kk = k[np.abs(x[k] - x0) < 2.2]
                if len(kk):
                    lst.append(int(kk[np.argmin(np.abs(y[kk] - mid) + .5 * np.abs(x[kk] - x0))]))
            lst = sorted(set(lst), key=lambda i: x[i])
            # nobody on the edge sticks out beyond both neighbours
            while len(lst) > 3:
                h = np.abs(y[lst] - mid)
                d = h[1:-1] - np.maximum(h[:-2], h[2:])
                if d.max() < .3:
                    break
                lst.pop(1 + int(d.argmax()))
            # no two on top of each other
            row.append([i for j, i in enumerate(lst) if j == 0 or x[i] - x[lst[j - 1]] > .5])
        out[e] = tuple(row)
    return out


CURVE = lid_curves()


class State:
    """The posed head of every shot: tag "fit" for the shots the shape was fitted to, "held" for the ones it never saw.
    P (N,V,3) points in head space, R, t, f, pp the camera, q (N,V,2) where they land in the 512 crop. V (N,n,3): the points of the mesh
    that is drawn, if GNM found the expressions (moves.py), else None. brows: with the brows moved as brows.py found them, if it has.
    moves: as moves.py has the shots, if it was run."""

    def __init__(self, sub, tag, brows=True, moves=True):
        self.sub, self.tag = Path(sub), tag
        self.H = self.sub.joinpath(*WORK)
        z = np.load(self.H / f"eyestate_{tag}.npz")
        self.P, self.R, self.t, self.f, self.pp, self.names, self.X = [z[k].astype(float) if k != "names"
            else z[k].astype(str) for k in ("P", "R", "t", "f", "pp", "names", "X")]
        k = np.load(self.H / "crop_kp.npz")
        o = {str(n): i for i, n in enumerate(k["names"])}
        i = [o[n] for n in self.names]
        self.kp, self.noise = k["kp"][i].astype(float), k["noise"][i].astype(float)
        self.N = len(self.names)
        self.V, self.first, f = None, None, self.H / f"moves_{tag}.npz"
        if moves and f.exists():
            m = np.load(f)
            assert np.array_equal(m["names"].astype(str), self.names), f"{f} is of other shots"
            self.V, self.P, self.R, self.t = (m[k] for k in "VPRt")
            self.first = {e: m["lids" + e] for e in "LR"}                        # the lids it has them with
            self.jaw, self.slide = m["jaw"], m["slide"]
        elif brows:
            from . import brows as b
            a = b.of(self)
            self.P = self.P if a is None else b.move(self.X, self.P, a)
        self.C = self.cam(self.P)
        self.q = self.pix(self.C)

    def mouth(self):
        """The saved solve of these shots, with the jaw as the posed heads have it: turned by jaw (N,3) about J, then moved by slide."""
        E = dict(np.load(self.H / f"eyestate_{self.tag}.npz"))
        E["slide"] = np.zeros((self.N, 3))
        return E if self.V is None else dict(E, jaw=self.jaw, slide=self.slide, lips_ok=np.ones(self.N, bool))

    def cam(self, P):
        return np.einsum("nij,nvj->nvi", self.R, P) + self.t[:, None]

    def pix(self, C):
        return self.f[:, None, None] * C[..., :2] / C[..., 2:] + self.pp[:, None]

    def native(self, i):
        im = cv2.imread(str(self.sub / "head" / "crops" / self.names[i]))
        h, w = im.shape[:2]
        m = max(h, w)
        q = np.zeros((m, m, 3), np.uint8)
        q[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = im
        return q, m / 512

    # (N,3) in head space
    def ball(self, e):
        a, b = BALL[e]
        return self.P[:, a:b].mean(1)

    # mm per crop pixel at that eye
    def mm(self, e):
        a, b = BALL[e]
        return self.C[:, a:b, 2].mean(1) / self.f * 1e3

    # how squarely the eye opening faces the camera
    def face(self, e):
        c = self.C[:, BALL[e][0]:BALL[e][1]].mean(1)
        o = np.einsum("nij,j->ni", self.R, np.array([.35 if e == "L" else -.35, 0, .94]))
        return -(o * c).sum(1) / np.linalg.norm(c, axis=1)

    def opening(self, e, q=None):
        """Lid opening in mm at the middle of the eye, along the picture's own lid direction: from the landmarks, and from the head."""
        q = self.q if q is None else q
        L, M, off = np.full(self.N, np.nan), np.full(self.N, np.nan), np.full((self.N, 2), np.nan)
        up, lo = CURVE[e]
        mm = self.mm(e)
        for i in range(self.N):
            a, b = self.kp[i, KP_UP[e]], self.kp[i, KP_LO[e]]
            ga, gb = (a[:, 2] > .5) & (self.noise[i, KP_UP[e]] < 2.5), (b[:, 2] > .5) & (self.noise[i, KP_LO[e]]
                < 2.5)
            if ga.sum() < 8 or gb.sum() < 8 or self.face(e)[i] < .5:
                continue
            ax = q[i, up[-1]] - q[i, up[0]]
            ax /= np.linalg.norm(ax)
            n = self.R[i][:2, 1]
            n = n - ax * (n @ ax)
            n /= np.linalg.norm(n)
            mid = (q[i, up[0]] + q[i, up[-1]]) / 2 @ ax

            def at(p):
                x, y = p @ ax, p @ n
                o = np.argsort(x)
                return np.interp(mid, x[o], y[o])
            la, lb, ha, hb = at(a[ga, :2]), at(b[gb, :2]), at(q[i, up]), at(q[i, lo])
            L[i], M[i] = (la - lb) * mm[i], (ha - hb) * mm[i]
            off[i] = (ha - la) * mm[i], (hb - lb) * mm[i]
        return L, M, off


def lids_of(s):
    """Each shot's lid settings, see lids.py: as lined up with the photos (eyelook.py) once that is done, before that from landmarks."""
    z = np.load(s.H / f"eyelids_{s.tag}.npz")
    return {e: z[e + "2" if e + "2" in z else e] for e in "LR"}


def number(name):
    """Frame number from a crop's file name."""
    return int(Path(str(name)).stem[-6:])


def photo(im, k, box, N):
    """The part of a picture inside box (x0, y0, side in crop pixels) at N x N; k picture pixels per crop pixel."""
    sc = box[2] * k / N
    A = np.float32([[sc, 0, box[0] * k + sc / 2 - .5], [0, sc, box[1] * k + sc / 2 - .5]])
    src = cv2.GaussianBlur(im, (0, 0), .4 * sc) if sc > 1 else im
    return cv2.warpAffine(src, A, (N, N), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)


def label_in(L, box, N):
    """Labels of the 512 crop inside the same box."""
    g = (np.arange(N) + .5) / N * box[2] - .5
    X, Y = np.meshgrid((g + box[0]).astype(np.float32), (g + box[1]).astype(np.float32))
    return cv2.remap(L, X, Y, cv2.INTER_NEAREST)
