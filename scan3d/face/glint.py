"""Lamps mirrored in the eyes. The front of an eye is a small round mirror, so where a lamp shows on it says which way the lamp is, far more
closely than shading does. Only lamps in front of the face can show, and only in shots with a sharp open eye: an eye that cannot be read
gets none, which was closer to the photos than lamps borrowed from the nearest shot.

As a light on the skin such a lamp was tried and gave nothing (skin left out of the solve was predicted no better than with a lamp in any
other direction): the direction is only good to some 20 degrees, and most light on a face comes from more than one lamp."""
import cv2
import numpy as np

from .common import BALL, lin
from .gaze import axis

IRIS, BULGE = 5.85, 7.8                              # mm: radius of a usual iris, and of the cornea in front of it
WIDE, N = 16., 128                                   # mm and pixels: side of the square looked at
SIZE, LONG, SLIM = (.08, 6.), 4.5, 2.5               # mm2, mm: smallest and largest spot that may be a lamp; how much longer than wide
RISE, CLEAR = 1.6, 2.                                # how far it rises above where it is cut out; above the iris, times the iris
MOST = 6                                             # lamps per eye
EDGE = .12                                           # mm: how softly a spot ends
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)


def cornea(p, i, e):
    """Centre and radius (m) of the cornea of eye e in shot i, in the camera: a ball that meets the eyeball along the iris edge."""
    r, ball = BULGE * p.iris / IRIS, p.rig.e[e]["r0"] * 1e3
    ahead = np.sqrt(ball ** 2 - p.iris ** 2) - np.sqrt(r ** 2 - p.iris ** 2)
    a = axis(p.gaze[i, 0] + (p.apart / 2 if e == "L" else -p.apart / 2), p.gaze[i, 1])
    return p.C2[i, slice(*BALL[e])].mean(0) + p.s.R[i] @ a * ahead * 1e-3, r * 1e-3


def lamp_at(p, i, e, q):
    """Direction (camera) of the lamp that shows at crop pixel q on eye e, None beside the eye."""
    s, (c, r) = p.s, cornea(p, i, e)
    ray = unit(np.r_[(q - s.pp[i]) / s.f[i], 1])
    b = ray @ c
    d = b * b - c @ c + r ** 2
    if d <= 0:
        return None
    n = (ray * (b - np.sqrt(d)) - c) / r
    return 2 * (n @ -ray) * n + ray


def shows_at(p, i, e, lamp):
    """The crop pixel at which a lamp in direction lamp (camera) shows on eye e."""
    s, (c, r) = p.s, cornea(p, i, e)
    v = unit(-c)
    for _ in range(3):                               # the mirror's normal halves the way to the lamp and to the camera
        x = c + r * unit(unit(lamp) + v)
        v = unit(-x)
    return s.f[i] * x[:2] / x[2] + s.pp[i]


def disc(p, i, e, lamp, area, xx, yy):
    """How much of the light of a lamp in direction lamp (camera), mirrored as a spot of area mm2, crop pixels (xx, yy) get: 0 to 1."""
    q, mm = shows_at(p, i, e, lamp), p.s.mm(e)[i]
    d = np.hypot(xx - q[0], yy - q[1]) * mm
    return 1 / (1 + np.exp((d - np.sqrt(area / np.pi)).clip(-3, 3) / EDGE))


def spots(p, i, e, im, k):
    """The lamps on the iris of eye e, brightest first: None if there is too little iris to tell, else a list of (crop pixel, area mm2,
    linear RGB it adds)."""
    s, mm = p.s, p.s.mm(e)[i]
    a = axis(p.gaze[i, 0] + (p.apart / 2 if e == "L" else -p.apart / 2), p.gaze[i, 1])
    c = p.C2[i, slice(*BALL[e])].mean(0)
    x = c + s.R[i] @ a * p.rig.e[e]["r0"]
    q = s.f[i] * x[:2] / x[2] + s.pp[i]
    g = ((np.arange(N) + .5) / N - .5) * WIDE / mm
    xx, yy = np.meshgrid(q[0] + g, q[1] + g)
    rgb = lin(cv2.remap(im.astype(np.float32), ((xx + .5) * k - .5).astype(np.float32), ((yy + .5) * k - .5).astype(np.float32),
        cv2.INTER_LINEAR) / 255.)[..., ::-1]
    y = rgb.mean(2)
    an, _, du, dl = p.ball_maps(i, e, c, xx, yy)
    on = (an < np.arcsin(p.iris / 13)) & (du > -.3) & (dl > -.3)
    if on.sum() < 200:
        return None
    dark, top = np.percentile(y[on], 40), y[on].max()
    out, taken = [], np.zeros((N, N), bool)
    # a lamp is dark all around: cut at some height it is an island, small and round, that rises well above the cut. A bit of the white,
    # or a wet lid, runs on
    for h in np.geomspace(1, .08, 12) * (top - dark):
        n, lab, st, mid = cv2.connectedComponentsWithStats((y > dark + h).astype(np.uint8))
        for j in range(1, n):
            area, (w, t) = st[j, 4] * (WIDE / N) ** 2, st[j, 2:4]
            at = tuple(np.round(mid[j][::-1]).astype(int))
            if not SIZE[0] < area < SIZE[1] or max(w, t) * WIDE / N > LONG or max(w, t) > SLIM * min(w, t) or not on[at]:
                continue
            m = lab == j
            peak = y[m].max() - dark
            if (m & taken).any() or peak < RISE * h or peak < max(CLEAR * dark, .03):
                continue
            taken |= m
            light = np.percentile(rgb[m], 90, 0) - np.median(rgb[on], 0)
            half = cv2.connectedComponents((y > dark + peak / 2).astype(np.uint8))[1]      # its width at half its height
            wide = (half == half[at]).sum() * (WIDE / N) ** 2
            area = wide if half[at] and wide < SIZE[1] else area
            out.append((q + ((mid[j] + .5) / N - .5) * WIDE / mm, area, light.clip(0)))
    return sorted(out, key=lambda o: -o[1] * o[2].sum())[:MOST]


def read(p):
    """What each eye of each shot shows, MOST lamps at most: at (N,2,MOST,2) crop pixel, area (N,2,MOST) mm2 (0: no more lamps, nan:
    cannot tell), rgb (N,2,MOST,3) linear light it adds, lamp (N,2,MOST,3) direction in the camera."""
    n = p.s.N
    none = lambda k: np.zeros((n, 2, MOST, k))
    out = dict(at=none(2), area=np.full((n, 2, MOST), np.nan), rgb=none(3), lamp=none(3))
    for i in range(n):
        for j, e in enumerate("LR"):
            if p.s.face(e)[i] < .5 or not p.eyes[i, j] or p.shut[i, j]:
                continue
            r = spots(p, i, e, *p.s.native(i))
            if r is None:
                continue
            out["area"][i, j] = 0
            r = [(*o, d) for o in r for d in [lamp_at(p, i, e, o[0])] if d is not None]
            for l, o in enumerate(r):
                out["at"][i, j, l], out["area"][i, j, l], out["rgb"][i, j, l], out["lamp"][i, j, l] = o
    return out


def save(p, tag):
    """lamps_<tag>.npz: the lamps in the eyes of every shot of Painter p."""
    r = read(p)
    np.savez(p.s.H / f"lamps_{tag}.npz", **r)
    told = ~np.isnan(r["area"][..., 0])
    print(f"{tag}: lamps mirrored in {(r['area'][..., 0][told] > 0).sum()} of the {told.sum()} eyes that can be read")
