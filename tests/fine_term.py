"""Checks the mesh that is drawn (scan3d/face/fine.py: GNM's skin laid on a head, and split eyeballs): it follows the head model, gives its
points back, stays off the eyeballs, and skin pulled up between points bends round instead of along the head model's edges.

    python tests/fine_term.py
"""
import tempfile

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from face_made_up import MP, Model, State, check, done, heads, save
from scan3d.face import brows, fine, gnm
from scan3d.face.common import BALL, F0, SKIN, SKIN_END

X = Model(MP).v.cpu().numpy()
F, eye, G = fine.mesh()
n = len(fine.laid()["ids"])
check("weights of a drawn point, off one", np.abs(np.asarray(G.sum(1))[:, 0] - 1).max(), 1e-6)
A = np.diag([1.1, .9, 1.2])
check("a straight stretch bends, mm", np.abs(fine.points(X @ A + 3) - (fine.points(X) @ A + 3)).max() * 1e3, 1e-3)
Y = fine.rest(X)
check("rest head told back from the drawn one, mm", np.abs(fine.back(Y, X) - X).max() * 1e3, 1e-6)
rough = F0[(F0 < SKIN_END).all(1) & SKIN[F0].all(1)]
out = np.flatnonzero((fine.parts("sock") == 0) & (fine.parts("socket") == 0) & (np.arange(len(Y)) < n))
i, w, d = gnm.near(Y[out], X, rough)
check("drawn skin off the head model's, mm (median)", np.median(d) * 1e3, .4)
check("faces to one of the head model's", len(rough) / (F < n).all(1).sum(), .6)
print(f"{n} skin points, {(F < n).all(1).sum()} skin faces ({len(rough)} in the head model)")
# brows go up on both sides: how sharply the skin around them turns from face to face, against the head model's own
s = np.zeros((1, 6))
s[0, 0] = 5
P = brows.move(X, X[None], {"L": s, "R": s})[0]
mid = brows.between_eyes(X)


def bend(P, F):
    m = trimesh.Trimesh(P, F, process=False)
    c = (P[F].mean(1) - mid) * 1e3
    near = (np.abs(c[:, 0]) < 55) & (c[:, 1] > 5) & (c[:, 1] < 45) & (c[:, 2] > -40)
    k = near[m.face_adjacency].all(1)
    return np.degrees(np.quantile(m.face_adjacency_angles[k], .95))


a, b = bend(P, F0[(F0 < SKIN_END).all(1)]), bend(fine.rest(X) + G @ (P - X), F[(F < n).all(1)])
print(f"turn between neighbouring faces around raised brows: {a:.1f} degrees, drawn {b:.1f}")
check("how sharp edges are against before", b / a, .7)
# posed heads: nothing but the lids' own thickness comes near an eyeball, the socket stays behind its surface
with tempfile.TemporaryDirectory() as t:
    save(t, "fit", heads(Model(MP), np.array([-20., 0, 25]), scale=1700.))
    S = State(t, "fit")
    for e, (a, b) in BALL.items():
        inner, _, into = fine.behind_lids(e)
        lid = np.zeros(n)
        lid[inner] = np.maximum(into, 1e-6)
        for j in range(S.N):
            V = fine.posed(S, j, S.P[j])[:n]
            r = np.linalg.norm(V - S.P[j][a:b].mean(0), axis=1) * 1e3
            r0 = np.linalg.norm(S.P[j][a:b] - S.P[j][a:b].mean(0), axis=1).mean() * 1e3
            check(f"skin inside eyeball {e} of head {j}, mm", max(r0 - r[lid == 0].min(), 0), 1e-3)
            check(f"socket in front of eyeball {e} of head {j}, mm", max(r[lid == 1].max() - r0, 0), .05)
# a mouth wide open: its lining does not come through the lips and the skin about them
with tempfile.TemporaryDirectory() as t:
    save(t, "fit", heads(Model(MP), np.array([0.]), jaw=32., scale=1700.))
    S = State(t, "fit")
    k = fine.behind_lips()[0]
    skin = np.flatnonzero((fine.parts("sock")[:n] == 0) & (fine.parts("socket")[:n] == 0))

    def through(V):
        N = trimesh.Trimesh(V, F[(F < n).all(1)], process=False).vertex_normals[skin]
        d, i = cKDTree(V[skin][:, :2]).query(V[k, :2])
        return ((V[k, 2] - V[skin][i, 2]) * 1e3)[(d < 1e-3) & (N[i, 2] > .5)].max()
    print(f"lining through the skin of a wide open mouth, left alone: {through((Y + G @ (S.P[0] - S.X))[:n]):.2f} mm")
    check("lining through the skin of a wide open mouth, mm", max(through(fine.posed(S, 0, S.P[0])[:n]), 0), .05)
done("fine")
