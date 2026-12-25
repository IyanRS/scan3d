"""Checks the fit of single teeth (scan3d/face/teeth_*.py): made-up teeth with their own widths, gaps and turns are drawn from many
sides, blurred and made noisy, and found again from average teeth. One such start finds the upper front teeth; heights and back teeth
stay partly wrong, which is why the score of the true teeth is printed next to the one reached.

    python tests/teeth_term.py
"""
import numpy as np
import torch

from face_made_up import check, done, turned
from scan3d.face import mouth_parts as mp
from scan3d.face import teeth_shape as ts
from scan3d.face.common import T32, gl
from scan3d.face.teeth_fit import PX, N, SH, Views, fit, hold_edges, score, smooth

# 1. with every control at rest the teeth are the average ones, point for point
A, B = mp.build(mp.START), ts.full(mp.START, np.zeros((28, 11)))
check("average teeth, two ways of building them, mm", np.abs(A[0] - B[0])[A[2] == mp.TOOTH].max() * 1e3, .02)
check("same triangles", float((A[1] != B[1]).sum()), 0)

# 2. teeth of a made-up person, seen from 18 sides
rng = np.random.default_rng(3)
n = 18
p, d, g = mp.START.copy(), rng.normal(0, .7, (28, 11)).clip(-1.4, 1.4) * ts.LOOSE, np.array([-6., 0])
p[0] = 1.0
d[:, 0] = np.abs(rng.normal(0, .7, 28))
v = object.__new__(Views)
yaw = np.linspace(-55, 55, n)
R = np.array([turned(y, rng.uniform(-10, 10), rng.uniform(-5, 5)) for y in yaw])
mid = np.array([0, -.0427, .040])
f, scale = 3661., PX * 1000                                              # one picture pixel per crop pixel
v.R, v.f = T32(R), T32(np.full(n, f))
v.t = T32(np.c_[-(R @ mid)[:, :2], f / scale - (R @ mid)[:, 2]])
v.pp = T32(np.zeros((n, 2)))
v.c, v.k = T32(np.zeros((n, 2))), T32(np.ones(n))
v.a, v.n = T32(np.tile([1., 0], (n, 1))), T32(np.tile([0, -1.], (n, 1)))
v.Rj, v.J, v.slide = T32(np.tile(turned(0) * [1, -1, -1], (n, 1, 1))), T32([0, -.02, -.02]), torch.zeros((n, 3), device="cuda")
v.x0, v.gl, v.N = torch.zeros((n, 12), device="cuda"), gl(), N
F, v.nt, v.ng = ts.faces()
v.F = torch.tensor(np.concatenate([F, F + v.nt + v.ng]), dtype=torch.int32, device="cuda").contiguous()
v.lipz, v.q, v.ids, v.fr, v.im = .060, np.full(n, 3.), np.arange(n), list(range(n)), np.zeros((n, 1))
x = rng.normal(0, 1, (n, 12)) * np.array([.4, .5, .4, 1.5, 1.5, 1] * 2)
v.m = torch.ones((n, N, N), device="cuda")
with torch.no_grad():
    o = v.draw(*ts.build(T32(p), T32(d), T32(g)), T32(x), T32(SH))
    seen = smooth((o[:, 0] + o[:, 1])[:, None], 1.2 * PX)[:, 0] > .15    # only the surroundings of the teeth count, as in photos
    y = (o[:, 0] + .85 * o[:, 1]) * T32(rng.uniform(.45, .85, n))[:, None, None] + .2 * o[:, 2] + .14 * o[:, 3]
    v.lum = (smooth(y[:, None], .3 * PX)[:, 0] + .02 * torch.randn_like(y)).clamp(.01, 1.2)
v.m = seen.float()
v.up = (o[:, 0] >= o[:, 1]).float()
v.area = v.m.sum((1, 2)) / PX ** 2
z = np.zeros((28, 11))
r = fit(v, p, z, np.zeros(2), 0 * x, SH, [(30, 2.5, False), (60, 1.6, True), (90, .8, True)])
W0 = np.r_[mp.UP[ts.I14, 0], mp.LO[ts.I14, 0]]


def edges(p, d):
    """Where the edges of the front teeth are along the arch, mm, against the row's own middle."""
    o = np.arange(7, 11)
    h = lambda ix: np.cumsum(W0[ix] * np.exp(d[ix, 6]) + d[ix, 0])
    e = p[0] * np.r_[-h(13 - o)[::-1], 0, h(o)]
    return e - e.mean()


front = np.r_[3:11]
turns = lambda d: d[front, 3]
check(f"edges of the upper front teeth off, mm (average teeth: {np.median(np.abs(edges(p, z) - edges(p, d))):.2f})", np.median(np.abs(edges(r[0], r[1]) - edges(p, d))), .25)
check(f"turn of the upper front teeth off, degrees (average teeth: {np.median(np.abs(turns(d))):.0f})", np.median(np.abs(turns(r[1]) - turns(d))), 5.)
v.m = v.m * v.up
s0, s1, s2 = (np.nanmedian(score(v, *a)[2]) for a in ((p, z, np.zeros(2), r[3], SH), r[:5], (p, d, g, x, SH)))
check(f"gaps and edges of the upper row explained (average teeth: {s0:.2f}, the true ones: {s2:.2f})", s1, .3, least=True)

# 3. edges read off photos go where they were read
E = [-20.6, -13, -8.6, -4.2, 1.7, 7., 15.]
h = hold_edges(z, 1.2, E)
w = np.exp(h[18:24, 6]) * W0[18:24] * 1.2 + h[18:24, 0] * 1.2 * (np.arange(18, 24) != 20) * (np.arange(18, 24) != 21) + .3 * np.isin(np.arange(18, 24), (20, 21))
check("given lower edges kept, mm", np.abs(w - np.diff(E)).max(), 1e-6)
done("teeth")
