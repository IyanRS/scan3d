"""Checks the opening of the mouth (scan3d/face/lips.py): heads with known jaws and expressions are turned into lip labels, and
the mouths are found again from jaws that open too little, with a lower lip as thick as it is seen.

    python tests/lips_term.py
"""
import tempfile

import numpy as np
import nvdiffrast.torch as dr
import torch

from face_made_up import F0, MP, T64, Model, State, check, done, gl, heads, pose, save
from scan3d.face.common import LOOP
from scan3d.face.lips import Lips, clip, throat, throat_faces

rng = np.random.default_rng(2)
M = Model(MP)
n = 16
jaw = np.r_[np.zeros(3), rng.uniform(4, 24, n - 3)]
e = np.zeros((n, M.E.shape[2]))
e[:, :10] = rng.normal(0, .5, (n, 10))
E = heads(M, rng.uniform(-35, 35, n), jaw, e, seed=2)
truth = E["P"]
# labels as the network gives them: 25 upper lip, 24 lower lip, 28 anything inside, 3 the rest of the face
F = F0[(F0 < 3931).all(1)]
tri = np.concatenate([F, throat_faces(5023)])
lips = np.zeros(5023, bool)
lips[LOOP] = True
for _ in range(9):
    lips[F[lips[F].any(1)]] = True
front = np.isin(np.arange(5023), np.r_[[x.cpu().numpy() for x in M.lips]].ravel())
near = np.linalg.norm(M.v.cpu().numpy()[:, None] - M.v.cpu().numpy()[front][None], axis=2).min(1) < .006
lower = M.wj.cpu().numpy() > .5
kind = np.where((lips | near)[tri.clip(0, 5022)].all(1), np.where(lower[tri.clip(0, 5022)].mean(1) > .5, 24, 25), 3)
kind[len(F):] = 28
with tempfile.TemporaryDirectory() as d:
    V = torch.cat([T64(truth), throat(T64(truth))], 1).cpu().numpy()
    C = np.einsum("nij,nvj->nvi", E["R"], V) + E["t"][:, None]
    q = E["f"][:, None, None] * C[..., :2] / C[..., 2:] + E["pp"][:, None]
    r, _ = dr.rasterize(gl(), clip(T64(q), T64(C[..., 2])), torch.tensor(tri, dtype=torch.int32, device="cuda"), (512, 512))
    t = r[..., 3].long().cpu().numpy()
    lab = np.where(t > 0, kind[(t - 1).clip(0)], 0).astype(np.uint8)
    inside = (lab == 28).sum((1, 2)) / 1600. ** 2 * 1e6
    # the search starts from jaws that open too little and an expression that is a little off
    start = dict(E, jaw=E["jaw"] * .7, e=e + rng.normal(0, .15, e.shape) * (np.arange(e.shape[1]) < 10))
    start["P"] = pose(M, E["X"], E["J"], start["e"], start["jaw"])[0]
    H = save(d, "fit", start)
    np.savez(H / "mouthlabels_fit.npz", lab=lab, shut=inside < 6)
    st = State(d, "fit")
    L = Lips(st, start, M)
    P = L.run(log=lambda *a: None)
    L.know(L.lip_end(P))
    P = L.run(log=lambda *a: None).cpu().numpy()

up, lo = (x.cpu().numpy() for x in M.lips)
mid = np.abs(M.v.cpu().numpy()[up, 0]) < .008
gap = lambda X: (X[:, up[mid]] - X[:, lo[mid]])[..., 1].mean(1) * 1e3
check("shots corrected", float(L.done.float().mean()), .85, least=True)
k = L.done.cpu().numpy()
check(f"mouth opening off, mm (at the start: {np.median(np.abs(gap(start['P']) - gap(truth))):.1f})",
    np.median(np.abs(gap(P) - gap(truth))[k]), 1.0)
check("worst, mm", np.abs(gap(P) - gap(truth))[k].max(), 3.)
check("closed mouths left open, mm", np.abs(gap(P) - gap(truth))[:3][k[:3]].max(), 1.)
V = M.v.cpu().numpy()
rim = np.flatnonzero((lips | near) & lower & (np.abs(V[:, 0]) < .008) & (V[:, 2] > V[lo[mid], 2].mean() - .004))
rim = rim[np.argsort(V[rim, 1])[:4]]                      # where the part labelled lower lip ends below
thick = lambda X: (X[:, lo[mid]].mean(1) - X[:, rim].mean(1))[:, 1] * 1e3
check(f"thickness of the lower lip off, mm (at the start: {np.median(np.abs(thick(start['P']) - thick(truth))):.1f})",
    np.median(np.abs(thick(P) - thick(truth))[k]), 1.5)
still = (M.v.cpu().numpy()[:, 1] > M.v.cpu().numpy()[up, 1].mean() + .03) & (np.arange(5023) < 3931)
check("upper face moved, mm", np.median(np.linalg.norm(P - start["P"], axis=2)[:, still]) * 1e3, .6)
done("lips")
