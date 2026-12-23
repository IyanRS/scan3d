"""Checks the finer mesh of the head (scan3d/face/fine.py): the model's points stay where they are, its texture places too, and skin that is
pulled up between points that are not bends round instead of along the model's edges.

    python tests/fine_term.py
"""
import numpy as np
import trimesh

from face_made_up import MP, Model, check, done
from scan3d.face import brows, fine
from scan3d.face.common import SKIN_END

X = Model(MP).v.cpu().numpy()
F, src, at, W = fine.mesh()
check("weights of a fine point, off one", np.abs(np.asarray(W.sum(1))[:, 0] - 1).max(), 1e-9)
check("the model's points moved, mm", np.abs(fine.points(X)[:len(X)] - X).max() * 1e3, 1e-6)
A = np.diag([1.1, .9, 1.2])
check("a straight stretch bends, mm", np.abs(fine.points(X @ A + 3) - (fine.points(X) @ A + 3)).max() * 1e3, 1e-6)
V = fine.points(X)
check("faces per face of the model", len(F) / len(np.unique(src)), 4 ** fine.ROUNDS)
corner = np.einsum("fkj,fjc->fkc", at, X[fine.F0[src]])
check("fine points off the model's faces, mm (median)", np.median(np.linalg.norm(V[F] - corner, axis=2)) * 1e3, .5)
# brows go up on both sides: how sharply the skin around them turns from face to face, against the model's own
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


rough = fine.F0[(fine.F0 < SKIN_END).all(1)]
skin = F[(fine.F0[src] < SKIN_END).all(1)]
a, b = bend(P, rough), bend(fine.points(P), skin)
print(f"turn between neighbouring faces around raised brows: {a:.1f} degrees, finer {b:.1f}")
check("how sharp edges are against before", b / a, .6)
done("fine")
