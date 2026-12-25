"""Checks how GNM's fit is taken over (scan3d/face/moves.py) on made-up shots: heads moved by GNM itself, seen by a known camera, must come
back with the same shape, place in the picture, jaw and opening of the eyes, and the eyes must go on looking where they did.

    python tests/moves_term.py
"""
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

from face_made_up import MP, Model, State, check, done, heads, save
from scan3d.face import fine, gnm, moves
from scan3d.face.gaze import axis
from scan3d.face.lids import rig_of, with_lids

rng = np.random.default_rng(0)
n, m = 5, gnm.model()
with tempfile.TemporaryDirectory() as d:
    save(d, "held", heads(Model(MP), rng.uniform(-30, 30, n), scale=1700.))
    s = State(d, "held")
    np.savez(s.H / "eyegaze_held.npz", gaze=rng.uniform(-.3, .3, (n, 2)))
    np.savez(s.H / "eyelids_held.npz", L=np.zeros((n, 2, 4)), R=np.zeros((n, 2, 4)))
    look = np.einsum("nij,nj->ni", s.R, axis(*np.load(s.H / "eyegaze_held.npz")["gaze"].T))
    Y, J, (Ra, ta) = gnm.wear(s.X)
    got, true = {}, []
    for i, name in enumerate(s.names):
        ex = rng.normal(0, .5, m["expression_basis"].shape[0]) * (rng.random(m["expression_basis"].shape[0]) < .1)
        ro, tr = np.zeros((4, 3)), rng.normal(0, .02, 3)
        ro[0] = rng.normal(0, .1, 3)
        W, _ = gnm.pose(ex, ro, tr, Y @ Ra.T + ta, J @ Ra.T + ta)
        # the camera that sees this head about where shot i has it
        A = s.R[i] @ Ra.T
        ext = np.eye(4)
        ext[:3, :3], ext[:3, 3] = A, s.t[i] - A @ ta
        got[name] = dict(expression=ex, rotations=ro, translation=tr, ext=ext, posed=W)
        true.append(W @ A.T + ext[:3, 3])
    out = moves.carry(s, got)
    now, ids = State(d, "held"), fine.laid()["ids"]
    k = np.flatnonzero((fine.parts("socket") == 0)[:len(ids)])
    off = [(now.V[i] @ now.R[i].T + now.t[i])[k] - true[i][ids[k]] for i in range(n)]
    check("points off GNM's in the camera, mm", np.abs(off).max() * 1e3, .05)
    turned = np.einsum("nij,nj->ni", now.R, axis(*np.load(s.H / "eyegaze_held.npz")["gaze"].T))
    check("eyes look elsewhere, degrees", np.degrees(np.arccos((turned * look).sum(1).clip(-1, 1))).max(), .01)
    # a second run starts from the first one's gaze
    moves.carry(State(d, "held", brows=False, moves=False), got)
    turned = np.einsum("nij,nj->ni", now.R, axis(*np.load(s.H / "eyegaze_held.npz")["gaze"].T))
    check("... after a second run", np.degrees(np.arccos((turned * look).sum(1).clip(-1, 1))).max(), .01)
    teeth = m["group"]["lower_teeth_and_gums"] & m["group"]["teeth"]
    E = now.mouth()
    a = np.einsum("nij,vj->nvi", Rotation.from_rotvec(E["jaw"]).as_matrix(), Y[teeth] - E["J"]) + E["J"] + E["slide"][:, None]
    b = np.stack([(true[i][teeth] - now.t[i]) @ now.R[i] for i in range(n)])
    check("lower teeth moved by the jaw, off GNM's, mm", np.median(np.linalg.norm(a - b, axis=2)) * 1e3, .5)
    rig = rig_of(now)
    check("lids changed by drawing them as found, mm", np.abs(with_lids(now, rig, now.first) - now.P).max() * 1e3, 1e-6)
# seating: a head shown turned and shifted is put back
P = Y[::7] + [0, 0, 2.]
R, t = Rotation.from_rotvec([.05, -.08, .03]).as_matrix(), np.array([.01, -.02, .05])
c = P.mean(0)
Q = (P - c) @ R.T + c + t
nrm = -Q / np.linalg.norm(Q, axis=1, keepdims=True)
R1, t1 = moves.seat(P, Q, 1700., nrm)
check("seated off, mm", np.abs(P @ R1.T + t1 - Q).max() * 1e3, .05)
done("moves")
